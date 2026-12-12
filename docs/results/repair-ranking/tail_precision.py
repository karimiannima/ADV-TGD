"""Numerical precision of both C36 DTD bootstrap contrasts, not new data."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from flow_risk import extract
from review_band import band_risk, fixture

SEEDS = tuple(range(37601, 37611))
REPS = 10_000
N = len(SEEDS) * REPS
DENOMINATOR = 160
P = 1 / DENOMINATOR


def tail_mass():
    # Binomial(N, 1/160), exact integers until the final division.
    q = DENOMINATOR - 1
    denominator = DENOMINATOR**N
    central = sum(math.comb(N, k) * q**(700-k) for k in range(550, 701))
    return (denominator - central * q**(N-700)) / denominator


def bounds(values):
    return np.quantile(values, [P, 1-P], axis=0, method="linear")


def summarize(blocks):
    values = np.concatenate(blocks)
    if values.shape != (N, 2) or not np.isfinite(values).all():
        raise ValueError("expected 100,000 paired replicates")
    # Rows are endpoints, columns within an endpoint are lower and upper ranks.
    ranks = np.array([[550, 701], [N+1-701, N+1-550]])
    bracket = np.sort(values, axis=0)[ranks-1]
    return dict(seeds=SEEDS, block_limits=[bounds(v).tolist() for v in blocks],
                pooled_limits=bounds(values).tolist(), ranks=ranks.tolist(),
                brackets=bracket.tolist(), outside_mass=tail_mass())


def block(scores, loss, labels, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(labels)
    counts = np.zeros((REPS, n), np.int16)
    for cat in sorted(set(labels)):
        ix = np.flatnonzero(labels == cat)
        draws = rng.integers(0, len(ix), size=(REPS, len(ix)))
        np.add.at(counts, (np.arange(REPS)[:, None], ix[draws]), 1)
    totals = np.zeros((REPS, 2))
    cuts = (n*70//100, n*80//100, n*90//100)
    for j in range(6):
        base = np.argsort(scores[:, j, 1], kind="stable")
        ranks = [np.argsort(np.argsort(scores[:, j, i], kind="stable")) for i in (0, 2)]
        for start in range(0, REPS, 128):
            part = slice(start, start+128)
            weight = counts[part][:, base]
            idx = np.repeat(np.tile(base, len(weight)), weight.ravel()).reshape(-1, n)
            errors = band_risk(idx, loss[:, j], ranks, *cuts)
            totals[part] += errors[:, [0, 2]] - errors[:, [1]]
    return totals / 6


def check():
    fixture()
    v = np.arange(1, N+1)
    example = summarize(np.split(np.column_stack([v, -v]), len(SEEDS)))
    np.testing.assert_allclose(example["pooled_limits"],
                               [[625.99375, -99375.00625], [99375.00625, -625.99375]])
    np.testing.assert_equal(np.array(example["brackets"])[:, :, 0], example["ranks"])
    if not 0 < example["outside_mass"] < 0.0025:
        raise ValueError("simulation coverage requirement failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    check()
    if args.archive is None:
        print("PASS: band fixture, quantiles, ranks, binomial bound")
    else:
        if not args.out or args.out.exists():
            raise ValueError("new output required")
        data = extract(args.archive, "DTD")
        result = summarize([block(*data, seed) for seed in SEEDS])
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print(result["pooled_limits"], result["brackets"], result["outside_mass"])
