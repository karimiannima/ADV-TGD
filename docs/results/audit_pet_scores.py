"""Check the Oxford-IIIT Pet result from public aggregates or archived case scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


def require(value, message):
    if not value:
        raise ValueError(message)


def close(actual, expected, label):
    require(len(actual) == len(expected) and all(
        math.isclose(a, b, abs_tol=1e-12, rel_tol=0) for a, b in zip(actual, expected)
    ), f"{label}: {actual} != {expected}")


def average(rows):
    return [fmean(col) for col in zip(*rows, strict=True)]


def audit(summary):
    a = summary["aggregate"]
    require(a["method_order"] == ["flow", "residual", "hybrid"], "arm order")
    require(a["comparisons"] == ["flow_minus_hybrid", "residual_minus_hybrid"], "gain order")
    breeds = a["per_breed"]
    require(len(breeds) == 37 and sum(v["n"] for v in breeds.values()) == summary["n"] == 3623,
            "cohort counts")
    for name, row in breeds.items():
        require(isinstance(row["n"], int) and row["n"] > 0, name)
        f, e, h = row["means"]
        close([f - h, e - h], row["gains"], name)
    means = average([v["means"] for v in breeds.values()])
    gains = [m - means[2] for m in means[:2]]
    close(means, a["means"], "arm means")
    close(gains, a["gains"], "paired gains")
    require(set(a["per_fit"]) == {"11", "29", "47"}, "fit labels")
    close(average(list(a["per_fit"].values())), gains, "fit mean")
    omitted = [average([v["gains"] for k, v in breeds.items() if k != skip]) for skip in breeds]
    return {"breed_weighted_means": means, "gains": gains, "per_fit_gains": a["per_fit"],
            "leave_one_breed_out_gain_ranges": [[min(col), max(col)] for col in zip(*omitted)]}


def case_check(archive, summary):
    import numpy as np

    cases, roster = [archive / n for n in ("CASES.npz", "ROSTER.json")]
    for path, pin in [(cases, summary["receipt_sha256"]["CASES.npz"]),
                      (roster, "90c27124943092e8798be6729ff44af0e12e239f7306d4a1bd12018d5f6fe192")]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == pin, f"{path.name} digest")
    breed = np.array([row["category"] for row in json.loads(roster.read_bytes())["test"]])
    a = summary["aggregate"]
    with np.load(cases, allow_pickle=False) as z:
        es = z["es"]
    require(es.shape == (3623, 2, 3, 3) and es.dtype == np.float64, "case shape or dtype")
    require(np.isfinite(es).all(), "nonfinite scores")
    photos = es.mean(axis=(1, 2))
    require(set(breed) == set(a["per_breed"]) and len(breed) == len(photos), "roster")
    require((a["bootstrap_seed"], a["bootstrap_replicates"], a["percentiles"]) ==
            (30113019, 20000, [1.25, 98.75]), "bootstrap protocol")
    rng = np.random.Generator(np.random.PCG64(30113019))
    reps = np.zeros((20000, 2))
    fit_means = []
    fit_reps = np.zeros((20000, 3, 2))
    for label in sorted(set(breed)):
        p = photos[breed == label]
        close(p.mean(axis=0), a["per_breed"][label]["means"], label)
        require(len(p) == a["per_breed"][label]["n"], label)
        g = p[:, :2] - p[:, [2]]
        # One index per photo shared by both contrasts; batching bounds peak memory.
        masks_averaged = es[breed == label].mean(axis=1)
        by_fit = masks_averaged[:, :, :2] - masks_averaged[:, :, [2]]
        for i in range(0, 20000, 100):
            ix = rng.integers(len(p), size=(100, len(p)))
            reps[i:i + 100] += g[ix].mean(axis=1)
            fit_reps[i:i + 100] += by_fit[ix].mean(axis=1)
        fit_means.append(masks_averaged.mean(axis=0))
    arms = np.mean(fit_means, axis=0)
    for key, row in zip(("11", "29", "47"), arms, strict=True):
        close(row[:2] - row[2], a["per_fit"][key], f"fit {key}")
    ci = np.percentile(reps / len(fit_means), [1.25, 98.75], axis=0, method="linear")
    for x, y in zip(ci, a["ci"], strict=True):
        close(x, y, "adjusted percentiles")
    return {"primary_ci_rows_lower_upper": ci.tolist(), "arm_means_by_fit": arms.tolist(),
            "per_fit_descriptive_ci_rows_lower_upper": np.percentile(
                fit_reps / len(fit_means), [2.5, 97.5], axis=0, method="linear").tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path(__file__).with_name(
        "conditional-flow-pet-hybrid.json"))
    parser.add_argument("--archive", type=Path, help="Optional local case-score/roster directory")
    parser.add_argument("--supplement", type=Path, default=Path(__file__).with_name(
        "conditional-flow-pet-audit.json"))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_bytes())
    result = audit(summary)
    supp = json.loads(args.supplement.read_bytes())
    require(supp["arm_order"] == summary["aggregate"]["method_order"] and
            supp["fit_order"] == [11, 29, 47], "supplement order")
    for row, name in zip(supp["case_audit"]["arm_means_by_fit"], ("11", "29", "47"), strict=True):
        close([row[0] - row[2], row[1] - row[2]], result["per_fit_gains"][name], f"fit {name}")
    pairs = list(zip(supp["distance_to_truth"], supp["ordered_pair_half_spread"], strict=True))
    close([a - b for a, b in pairs], result["breed_weighted_means"], "score decomposition")
    other = [a - (8/7)*b for a, b in pairs]
    result["off_diagonal_spread_gains"] = [v - other[2] for v in other[:2]]
    if args.archive is not None:
        result["archived_cases"] = case_check(args.archive, summary)
        for key, found in result["archived_cases"].items():
            import numpy as np
            np.testing.assert_allclose(found, supp["case_audit"][key], rtol=0, atol=1e-12)
    result["source"] = "aggregate + archived cases" if args.archive else "public aggregate only; no resampling"
    print(json.dumps(result, indent=2))
