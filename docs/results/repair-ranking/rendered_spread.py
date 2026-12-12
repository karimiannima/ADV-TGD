"""Pet: control the diversity credit of the delivered sets, in expectation."""
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np

from selective_risk import PARENTS, bound_file, require, sha

I, J = np.triu_indices(8, 1)


def render(point, delta, grid):
    return np.rint(np.clip(point + delta * (grid[:, None, None] / 256), 0, 255))


def credit(x):
    # Integer-valued doubles: squared differences are exact before division.
    gram = x @ x.swapaxes(1, 2)
    diag = np.diagonal(gram, axis1=1, axis2=2)
    squared = diag[:, I] + diag[:, J] - 2 * gram[:, I, J]
    return np.sqrt(squared / x.shape[2]).sum(1) / (64 * 255)


def match(point, delta, target):
    lo = np.zeros(len(target), dtype=int)
    hi = np.full_like(lo, 8192)
    require((credit(render(point, delta, hi)) >= target-1e-13).all(), "unbracketed")
    for _ in range(13):
        mid = (lo+hi)//2
        below = credit(render(point, delta, mid)) < target-1e-13
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    a, b = render(point, delta, lo), render(point, delta, hi)
    left, right = credit(a), credit(b)
    require(np.all((hi-lo == 1) & (left <= target+1e-13) & (right >= target-1e-13)), "bracket")
    # The lottery chooses a complete set, not independent members.
    w = np.divide(target-left, right-left, out=np.ones_like(left),
                  where=np.abs(right-target) > 1e-13).clip(0, 1)
    nearest = (np.abs(right-target) < np.abs(target-left)).astype(float)
    return a, b, np.stack([w, nearest], axis=1)


def score(flow, bank, point, truth):
    x, z = (v.reshape(len(v), 8, -1).astype(float) for v in (flow, bank))
    p = point.reshape(len(x), 1, -1).astype(float)
    hybrid = np.rint(np.clip(p + (x-x.mean(1, keepdims=True)), 0, 255))
    target = credit(hybrid)
    a, b, w = match(p, z-z.mean(1, keepdims=True), target)

    def distance(v):
        err = v - truth.reshape(len(v), 1, -1)
        return np.sqrt(np.mean(err**2, axis=2)).mean(1) / 255

    def combine(fn, base):
        return np.column_stack([base, (1-w)*fn(a)[:, None] + w*fn(b)[:, None]])

    credits = combine(credit, target)
    diff = np.abs(credits[:, 1:]-credits[:, :1])
    require(diff[:, 0].max() <= 1e-11, "credit mismatch")
    return combine(distance, distance(hybrid))-credits, credits, diff.max(0)


def cases(folder):
    pin, n, _, _ = PARENTS["Pet"]
    check = json.loads(bound_file(folder/"VERIFIED.json", pin))
    rows = json.loads(bound_file(folder/"ROSTER.json", check["roster"]))["test"]
    require(check["status"]=="PASS" and check["seeds"]==[11,29,47] and len(rows)==n
            and check["method_order"]==["flow","residual","hybrid"], "parent")
    with np.load(io.BytesIO(bound_file(folder/"CASES.npz", check["cases"])), allow_pickle=False) as z:
        original = z["es"][:, :, :, 2]
    es, credits = (np.empty((n, 2, 3, 3)) for _ in range(2))
    peak = np.zeros(2)
    offset = 0
    for item in check["shards"]:
        l, u = item["start"], item["end"]
        require(offset==l<u<=n, "order")
        with np.load(io.BytesIO(bound_file(folder/item["file"], item["sha256"])), allow_pickle=False) as z:
            truth = z["truth"]
            for i, row in enumerate(rows[l:u]):
                require([sha(t.tobytes()) for t in truth[i]]==row["tiles"], "truth")
            y = np.repeat(truth.reshape(-1, 48, 48, 3), 3, axis=0)
            p = z["direct"].reshape(-1, 48, 48, 3)
            x, b = (z[k].reshape(-1, 8, 48, 48, 3) for k in ("flow","residual"))
        for start in range(0, len(y), 8):
            section = slice(start, start+8)
            values, spread, gap = score(x[section], b[section], p[section], y[section])
            es[l:u].reshape(-1, 3)[section] = values
            credits[l:u].reshape(-1, 3)[section] = spread
            peak = np.maximum(peak, gap)
        offset = u
    require(offset==n and np.isfinite(es).all(), "incomplete")
    np.testing.assert_allclose(es[..., 0], original, atol=1e-11, rtol=0)
    return np.array([r["category"] for r in rows]), es, credits, peak


def analyze(labels, es, credits, peak):
    groups = [np.flatnonzero(labels==c) for c in sorted(set(labels))]
    require(len(groups)==37, "breeds")

    def balanced(arr):
        return np.mean([arr[g].mean(0) for g in groups], axis=0)

    contrasts = es[..., 1:]-es[..., :1]
    photo = contrasts[..., 0].mean((1, 2))
    rng = np.random.Generator(np.random.PCG64(3819))
    samples = np.zeros(10000)
    for g in groups:
        ix = rng.integers(0, len(g), size=(10000, len(g)))
        samples += photo[g[ix]].mean(1)/len(groups)
    return dict(order=["hybrid", "matched_lottery", "nearest"], n=len(labels),
                scores=balanced(es.mean((1,2))).tolist(),
                credits=balanced(credits.mean((1,2))).tolist(), max_gap=peak.tolist(),
                by_fit=balanced(contrasts.mean(1)).tolist(),
                gains=balanced(contrasts.mean((1,2))).tolist(),
                primary_limits=np.percentile(samples, [2.5,97.5], method="linear").tolist())


def fixture():
    p = np.full((2,1,1), 120.)
    dev = np.tile(np.array([-1.]*4+[1.]*4)[None,:,None], (2,1,1))
    a,b,w = match(p, dev, np.array([0., 1.25/510]))
    # Four copies on each side yield a credit of amplitude / 510.
    np.testing.assert_allclose([credit(a)[1], credit(b)[1]], [1/510,2/510])
    np.testing.assert_allclose(w[1], [0.25,0])
    assert np.isfinite(w).all()
    try:
        match(p, dev, np.ones(2))
    except ValueError:
        return
    raise AssertionError("unreachable target accepted")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    fixture()
    if not args.archive:
        print("PASS: adjacent levels, exact mixture, flat and unreachable targets")
    else:
        require(args.out and not args.out.exists(), "new output required")
        start = time.process_time()
        result = analyze(*cases(args.archive))
        result["cpu_seconds"] = time.process_time()-start
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print(result)
