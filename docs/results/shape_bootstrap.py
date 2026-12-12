"""Paired, fixed-category photo bootstrap for the Cycle 24 shape/scale diagnostic."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

CELLS = ("FF", "FE", "EF", "EE")
REGIMES = ("unbounded", "returned_rgb8")
EFFECTS = ("shape", "scale", "total", "shape_at_flow_spread", "shape_at_empirical_spread")
REPLICATES = 10_000
PERCENTILES = (1.25, 98.75)
ATOL = 1e-11


class _Cohort(NamedTuple):
    n: int
    categories: int
    seed: int
    cases: str
    roster: str


# Case hashes: Cycle 24 RESULT. Roster hashes: Cycle 24 FREEZE and parent VERIFIED.
_COHORTS = MappingProxyType({
    "Flowers": _Cohort(128, 8, 241201,
        "3467257d1ec125a2d69185701d69ec61d705951b9266c517a0f398ca27ae253c",
        "8c94b4fa6d77df29a2e440f49ca73daf0d947185a7e408301b7332da4bfcf12a"),
    "DTD": _Cohort(1752, 47, 241202,
        "917111f9cef6e3453a158bb7978dc2f7a26997aad2c5f029a8371ad6b3f0f2db",
        "fb156528718980cad5341867c28df5004c99fecc147ab879d75a3e1e99581008"),
})
_SUMMARY = "1aa67e84c09e4eca515f428c57698d535fcb887da07f1d39f3c60e91edcf37f2"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _authenticated(path, expected, role):
    path = Path(path)
    _require(path.is_file(), f"missing or nonregular {role} file")
    # Keep the actual verified bytes; never reopen a path to parse it.
    with path.open("rb") as stream:
        data = stream.read(4 * 1024**2 + 1)
    _require(len(data) <= 4 * 1024**2 and hashlib.sha256(data).hexdigest() == expected,
             f"{role} SHA-256 mismatch")
    return data


def _effects(x):
    ff, fe, ef, ee = np.moveaxis(x, -1, 0)
    at_f, at_e = ef - ff, ee - fe
    return np.stack(((at_f + at_e)/2, ((fe - ff) + (ee - ef))/2,
                     ee - ff, at_f, at_e), axis=-1)


def bootstrap(es, categories, *, seed, replicates=REPLICATES):
    """Compute arrays from float64 ES[photo,mask,fit,regime,cell] (not a file verifier)."""
    es = np.asarray(es)
    _require(es.ndim == 5 and es.shape[1:] == (2, 3, 2, 4) and (es.dtype.kind, es.itemsize) == ("f", 8)
             and np.isfinite(es).all(), "expected finite float64 ES[photo,2,3,2,4]")
    _require(not isinstance(categories, (str, bytes)), "expected a sequence of category labels")
    labels = list(categories)
    _require(len(labels) == len(es) > 0 and all(isinstance(c, str) and c.strip() for c in labels),
             "expected one category label per photo")
    _require(isinstance(replicates, int) and not isinstance(replicates, bool) and replicates >= 2,
             "expected at least two replicates")
    rng = np.random.Generator(np.random.PCG64(seed))
    photo = es.mean(axis=(1, 2))
    photo_effects = _effects(photo)
    samples = np.zeros((replicates, 2, 5))
    per_category, fits = {}, []
    for c in sorted(set(labels)):
        ids = np.flatnonzero(np.asarray(labels) == c)  # original roster order
        group = photo_effects[ids]
        per_category[c] = {"n": len(ids), "means": photo[ids].mean(0)}
        fits.append(es[ids].mean(axis=(0, 1)))
        for start in range(0, replicates, 256):
            block = samples[start:start+256]
            indices = rng.integers(len(ids), size=(len(block), len(ids)), dtype=np.int64)
            block += group[indices].mean(1)  # one photo draw for all regimes and effects
    means = np.mean([row["means"] for row in per_category.values()], axis=0)
    ci = np.percentile(samples / len(per_category), PERCENTILES, axis=0, method="linear")
    return dict(means=means, effects=_effects(means), by_fit=_effects(np.mean(fits, axis=0)),
                paired_percentiles=ci, per_category=per_category)


def _native(case_bytes, roster_bytes, spec):
    roster = json.loads(roster_bytes)
    rows = roster.get("test") if isinstance(roster, dict) else None
    _require(isinstance(rows, list) and len(rows) == spec.n, "invalid test roster length")
    _require(all(isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k].strip()
                 for k in ("member", "category")) for r in rows), "invalid roster row")
    labels = [r["category"] for r in rows]
    _require(len({r["member"] for r in rows}) == spec.n and len(set(labels)) == spec.categories,
             "duplicate photo or wrong category count")
    with np.load(io.BytesIO(case_bytes), allow_pickle=False) as z:
        _require(sorted(z.files) == ["credit", "es", "outside"], "invalid native NPZ members")
        es, credit, outside = (z[k] for k in ("es", "credit", "outside"))
    shape = (spec.n, 2, 3, 2, 4)
    for a in (es, credit):
        _require(a.shape == shape and (a.dtype.kind, a.itemsize) == ("f", 8) and np.isfinite(a).all(),
                 "invalid native float64 array")
    _require(np.all(credit >= 0), "invalid native diversity credit")
    _require(outside.shape == (spec.n, 2, 3, 4) and (outside.dtype.kind, outside.itemsize) == ("i", 8)
             and np.all((0 <= outside) & (outside <= 8*48*48*3)), "invalid native outside counts")
    return es, credit, outside, labels


def verify(cohort, cases, roster, summary):
    """Verify three pinned local files; return only aggregate results (JSON-compatible)."""
    _require(cohort in _COHORTS, "cohort must be Flowers or DTD")
    spec = _COHORTS[cohort]
    cb = _authenticated(cases, spec.cases, "case archive")
    rb = _authenticated(roster, spec.roster, "roster")
    sb = _authenticated(summary, _SUMMARY, "published summary")
    es, credit, outside, labels = _native(cb, rb, spec)
    pub = json.loads(sb)
    _require(tuple(pub["cell_order"]) == CELLS and tuple(pub["regimes"]) == REGIMES and
             tuple(pub["effect_order"]) == EFFECTS, "published axes mismatch")
    settings = pub["bootstrap"]
    _require(settings["replicates"] == REPLICATES and tuple(settings["percentiles"]) == PERCENTILES
             and settings["seed"][cohort] == spec.seed and settings["unit"] == "whole photo within fixed category",
             "published bootstrap settings mismatch")
    ref = pub["datasets"][cohort]
    _require((ref["case_sha256"], ref["n"], ref["categories"], ref["matched_cases"]) ==
             (spec.cases, spec.n, spec.categories, spec.n*6), "published cohort mismatch")
    got = bootstrap(es, labels, seed=spec.seed)
    labs = np.array(labels)
    def category_mean(array):
        photo = array.mean((1, 2))
        return np.mean([photo[labs == c].mean(0) for c in sorted(set(labels))], axis=0)
    got["credit_means"] = category_mean(credit)
    got["outside_fraction"] = category_mean(outside) / (8*48*48*3)
    errors = {}
    def compare(key, actual, target):
        a, b = np.asarray(actual), np.asarray(target)
        _require(a.shape == b.shape and b.dtype.kind in "fiu" and np.isfinite(b).all(),
                 f"invalid reference: {key}")
        error = float(np.max(np.abs(a-b)))
        _require(error <= ATOL, f"{key}: max absolute difference {error:.6g} exceeds {ATOL:g}")
        errors[key] = error
    for k in ("means", "effects", "paired_percentiles", "by_fit", "credit_means", "outside_fraction"):
        compare(k, got[k], ref[k])
    cats = sorted(got["per_category"])
    _require(set(cats) == set(ref["per_category"]) and all(got["per_category"][c]["n"] ==
             ref["per_category"][c]["n"] for c in cats), "published category membership mismatch")
    compare("per_category.means", [got["per_category"][c]["means"] for c in cats],
            [ref["per_category"][c]["means"] for c in cats])
    return dict(status="PASS", cohort=cohort, photos=spec.n, categories=spec.categories, cases=spec.n*6,
                sha256=dict(cases=spec.cases, roster=spec.roster, summary=_SUMMARY),
                seed=spec.seed, replicates=REPLICATES, percentiles=PERCENTILES, cell_order=CELLS,
                regimes=REGIMES, effect_order=EFFECTS, means=got["means"].tolist(),
                effects=got["effects"].tolist(), paired_percentiles=got["paired_percentiles"].tolist(),
                absolute_tolerance=ATOL, relative_tolerance=0, max_abs_error=errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=tuple(_COHORTS), required=True)
    for name in ("cases", "roster", "summary"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = verify(**vars(args))
    except (ValueError, KeyError, OSError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
