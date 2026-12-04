"""Synthetic tests. No research files, published estimates or image data are used."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import shape_bootstrap as sb


def toy():
    rng = np.random.default_rng(83)
    labels = ["z", "a", "z", "m", "a", "z", "z", "z", "z"]
    shape = (len(labels), 2, 3, 2, 4)
    es = rng.uniform(.1, .25, shape)
    es[..., 3] += np.arange(len(labels))[:, None, None, None] * .1
    return dict(es=es, credit=rng.uniform(.01, .05, shape),
                outside=rng.integers(0, 87, (*shape[:3], 4), dtype=np.int64)), labels


def pack(data):
    stream = io.BytesIO()
    np.savez_compressed(stream, **data)
    return stream.getvalue()


def roster(labels):
    return json.dumps({"test": [{"member": f"toy-{i}", "category": c}
                                for i, c in enumerate(labels)]}).encode()


def oracle(es, labels, seed, reps):
    # Resample original row IDs and average the four cells first; then contrast.
    groups = [[1, 4], [3], [0, 2, 5, 6, 7, 8]]  # sorted a,m,z; original row order
    assert [[labels[i] for i in g] for g in groups] == [["a"]*2, ["m"], ["z"]*6]
    def contrasts(cells):
        ff, fe, ef, ee = cells.T
        total = ee-ff
        shape = (ef-ff + (ee-fe)) * .5
        return np.array([shape, total-shape, total, ef-ff, ee-fe]).T
    gen = np.random.Generator(np.random.PCG64(seed))
    photo = es.mean(2).mean(1)
    sample = np.zeros((reps, 2, 4))
    for g in groups:
        chosen = gen.choice(g, size=(reps, len(g)))
        sample += photo[chosen].mean(1)/3
    samples = np.stack([contrasts(sample[:, r, :]) for r in range(2)], axis=1)
    means = sum(photo[g].mean(0) for g in groups)/3
    return means, contrasts(means), np.quantile(samples, [.0125, .9875], axis=0, method="linear")


class BootstrapTests(unittest.TestCase):
    def test_paired_oracle_unequal_categories(self):
        data, labels = toy()
        got = sb.bootstrap(data["es"], labels, seed=51, replicates=731)
        for key, want in zip(("means", "effects", "paired_percentiles"), oracle(data["es"], labels, 51, 731)):
            np.testing.assert_allclose(got[key], want, atol=5e-15, rtol=0)
        self.assertFalse(np.allclose(got["means"], data["es"].mean(axis=(0, 1, 2))))
        self.assertEqual([got["per_category"][c]["n"] for c in ("a", "m", "z")], [2, 1, 6])

    def test_signed_cells_in_both_regimes(self):
        # Shape and scale have opposite signs. Matched contrasts are not interchangeable.
        cells = np.array([[7., 2., 13., 4.], [5., 14., 2., 9.]])
        es = np.broadcast_to(cells, (4, 2, 3, 2, 4))
        got = sb.bootstrap(es, ["b", "a", "b", "b"], seed=41, replicates=17)
        expected = [[4., -7., -3., 6., 2.], [-4., 8., 4., -3., -5.]]
        for actual in (got["effects"], *got["by_fit"], *got["paired_percentiles"]):
            np.testing.assert_array_equal(actual, expected)

    def test_hand_derived_nonconstant_percentiles(self):
        # In units of 1/16, category a's two shape effects are 0 and 8;
        # b's single effect is 4. With seed 3, a's four index pairs are
        # (1,0), (0,0), (0,1), (1,1). Equal-category replicates sort to
        # [2,4,4,6]. Linear endpoint ranks are 3/80 and 3-3/80.
        v = np.array([0., 4., 8.])/16
        es = np.zeros((3, 2, 3, 2, 4))
        es[..., 0, 2:] = v[:, None, None, None]
        es[..., 1, :2] = v[:, None, None, None]
        got = sb.bootstrap(es, ["a", "b", "a"], seed=3, replicates=4)
        # Shape, total and both matched-spread contrasts coincide here;
        # paired delivered effects reverse sign, so the endpoints exchange roles.
        # This checks pairing and interpolation, not photo order within a category.
        low, high = 83/640, 237/640
        unit = np.array([1., 0., 1., 1., 1.])
        expected = [[low*unit, -high*unit], [high*unit, -low*unit]]
        np.testing.assert_allclose(got["paired_percentiles"], expected, atol=2e-16, rtol=0)

    def _reject_swapped_table(self, field):
        # Closed-form file fixture, independent of bootstrap(), _effects() and
        # oracle(). Both photos of each category agree, so both CI bounds are
        # the point estimate. Offsets change cell means but cancel in contrasts.
        labels = ["b", "a", "b", "a"]
        cells = np.array([[7., 2., 13., 4.], [5., 14., 2., 9.]])
        effect = np.array([[4., -7., -3., 6., 2.], [-4., 8., 4., -3., -5.]])/64
        es = np.empty((4, 2, 3, 2, 4))
        for i, mask, fit in np.ndindex(4, 2, 3):
            offset = (10 if labels[i] == "b" else 0) + 2*mask
            es[i, mask, fit] = ((fit+1)*cells + offset)/64
        cb = pack(dict(es=es, credit=np.full(es.shape, 1/8),
                       outside=np.zeros((4, 2, 3, 4), dtype=np.int64)))
        rb = roster(labels)
        h = lambda b: hashlib.sha256(b).hexdigest()
        spec = sb._Cohort(4, 2, 13, h(cb), h(rb))
        row = dict(n=4, categories=2, matched_cases=24, case_sha256=h(cb),
                   means=(2*cells+6)/64, effects=2*effect,
                   paired_percentiles=[2*effect, 2*effect], by_fit=[effect, 2*effect, 3*effect],
                   credit_means=np.full((2, 4), 1/8), outside_fraction=[0]*4,
                   per_category={"a":{"n":2, "means":(2*cells+1)/64},
                                 "b":{"n":2, "means":(2*cells+11)/64}})
        ref = dict(cell_order=["FF","FE","EF","EE"], regimes=["unbounded","returned_rgb8"],
                   effect_order=["shape","scale","total","shape_at_flow_spread","shape_at_empirical_spread"],
                   bootstrap=dict(replicates=10000, seed={"Toy":13}, percentiles=[1.25,98.75],
                                  unit="whole photo within fixed category"), datasets={"Toy":row})
        with tempfile.TemporaryDirectory() as tmp, patch.object(sb, "_COHORTS", {"Toy":spec}):
            paths = [Path(tmp)/name for name in ("cases", "roster", "summary")]
            paths[0].write_bytes(cb)
            paths[1].write_bytes(rb)
            def verify():
                data = json.dumps(ref, default=lambda a: a.tolist()).encode()
                paths[2].write_bytes(data)
                # Re-pin the synthetic reference so rejection must come from
                # the numerical comparison, not an unrelated SHA mismatch.
                with patch.object(sb, "_SUMMARY", h(data)):
                    return sb.verify("Toy", *paths)
            self.assertEqual(verify()["status"], "PASS")
            if field == "per_category.means":
                cats = row["per_category"]
                cats["a"]["means"], cats["b"]["means"] = cats["b"]["means"], cats["a"]["means"]
            else:
                row[field] = row[field][::-1]
            with self.assertRaisesRegex(ValueError, "^" + field.replace(".", "[.]") + ": max absolute difference"):
                verify()

    def test_reject_switched_regime_means(self):
        self._reject_swapped_table("means")

    def test_reject_switched_fit_effects(self):
        self._reject_swapped_table("by_fit")

    def test_reject_switched_category_means(self):
        self._reject_swapped_table("per_category.means")

    def test_native_schema_rejections(self):
        data, labels = toy()
        spec = sb._Cohort(9, 3, 7, "", "")
        rb = roster(labels)
        for bad in (dict(es=data["es"]), {**data, "es": data["es"].astype("f4")},
                    {**data, "es": data["es"].swapaxes(1, 2)},
                    {**data, "credit": np.full(data["es"].shape, np.nan)},
                    {**data, "outside": -data["outside"]-1}, {**data, "outside": data["outside"].astype(float)},
                    {**data, "es": np.zeros((1,), dtype=object)}):
            with self.assertRaises(ValueError):
                sb._native(pack(bad), rb, spec)
        duplicate = json.loads(rb)
        duplicate["test"][2]["member"] = duplicate["test"][0]["member"]
        for bad in (b"{}", roster(labels[1:]), roster(["a"]*len(labels)), roster([None]*len(labels)),
                    json.dumps(duplicate).encode()):
            with self.assertRaises(ValueError):
                sb._native(pack(data), bad, spec)

    def test_both_pins_before_either_parser(self):
        data, labels = toy()
        good = [pack(data), roster(labels), b"{}"]
        h = lambda b: hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/k for k in ("cases", "roster", "summary")]
            specs = {"Toy": sb._Cohort(len(labels), 3, 41, h(good[0]), h(good[1])),
                     "Other": sb._Cohort(len(labels), 3, 42, h(good[0]), h(roster(labels[::-1])))}
            with (patch.object(sb, "_COHORTS", specs), patch.object(sb, "_SUMMARY", h(good[2])),
                  patch.object(np, "load") as np_load, patch.object(json, "loads") as json_load):
                for p, b in zip(paths, good):
                    p.write_bytes(b)
                with self.assertRaisesRegex(ValueError, "roster SHA-256"):
                    sb.verify("Other", *paths)
                for p, b in zip(paths, good):
                    p.write_bytes(b+b"!")
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        sb.verify("Toy", *paths)
                    p.unlink()
                    with self.assertRaisesRegex(ValueError, "missing"):
                        sb.verify("Toy", *paths)
                    p.write_bytes(b)
                np_load.assert_not_called()
                json_load.assert_not_called()

    def test_verify_generated_files_and_wrong_ci(self):
        data, labels = toy()
        cb, rb = pack(data), roster(labels)
        h = lambda b: hashlib.sha256(b).hexdigest()
        spec = sb._Cohort(len(labels), 3, 41, h(cb), h(rb))
        means, effects, ci = oracle(data["es"], labels, 41, 10000)
        groups = [np.flatnonzero(np.asarray(labels)==c) for c in sorted(set(labels))]
        macro = lambda x: np.mean([x[g].mean((0, 1, 2)) for g in groups], axis=0)
        by_fit = [oracle(np.repeat(data["es"][:, :, i:i+1], 3, axis=2), labels, 7, 2)[1]
                  for i in range(3)]
        row = dict(n=9, categories=3, matched_cases=54, case_sha256=h(cb), means=means,
                   effects=effects, paired_percentiles=ci, by_fit=by_fit, credit_means=macro(data["credit"]),
                   outside_fraction=macro(data["outside"])/(8*48*48*3), per_category={
                       labels[g[0]]: dict(n=len(g), means=data["es"][g].mean((0, 1, 2))) for g in groups})
        summary = dict(cell_order=sb.CELLS, regimes=sb.REGIMES, effect_order=sb.EFFECTS,
                       bootstrap=dict(replicates=10000, seed={"Toy":41}, percentiles=[1.25, 98.75],
                                      unit="whole photo within fixed category"), datasets={"Toy":row})
        with tempfile.TemporaryDirectory() as tmp, patch.object(sb, "_COHORTS", {"Toy":spec}):
            paths = [Path(tmp)/k for k in ("cases", "roster", "summary")]
            paths[0].write_bytes(cb)
            paths[1].write_bytes(rb)
            for broken in (False, True):
                if broken:
                    ci[1, 1, 4] += 1e-5
                doc = json.dumps(summary, default=lambda a: a.tolist()).encode()
                paths[2].write_bytes(doc)
                with patch.object(sb, "_SUMMARY", h(doc)):
                    if broken:
                        with self.assertRaisesRegex(ValueError, "paired_percentiles"):
                            sb.verify("Toy", *paths)
                    else:
                        self.assertEqual(sb.verify("Toy", *paths)["status"], "PASS")

    def test_import_and_cli_failure(self):
        run = lambda *args: subprocess.run([sys.executable, "-B", *args], capture_output=True,
                                           cwd=Path(__file__).resolve().parent, text=True)
        imported = run("-c", "import shape_bootstrap")
        self.assertEqual((imported.returncode, imported.stdout, imported.stderr), (0, "", ""))
        missing = run("shape_bootstrap.py", "--cohort", "DTD", "--cases", "missing-toy.npz",
                      "--roster", "missing.json", "--summary", "missing.json")
        self.assertNotEqual(missing.returncode, 0)
        self.assertFalse(missing.stdout)
        self.assertNotIn("Traceback", missing.stderr)


if __name__ == "__main__":
    unittest.main()
