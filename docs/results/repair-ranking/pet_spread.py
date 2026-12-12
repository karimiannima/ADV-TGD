"""Matched-spread diagnostic on saved C19 outputs. Reuses the public four-cell scorer."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

import shape_scale as scoring


def require(x, name):
    if not x:
        raise ValueError(name)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, path.name)
    return data


def sources(folder):
    receipt = json.loads(read(folder/"VERIFIED.json",
        "63c8fcb62e0b9c56fe30b6a47dfaa0a1d436af74b085cf1c218ebc418cfe562a"))
    rows = json.loads(read(folder/"ROSTER.json", receipt["roster"]))["test"]
    n = len(rows)
    require(receipt["status"] == "PASS" and n == 3623 and receipt["seeds"] == [11,29,47]
            and receipt["method_order"] == ["flow","residual","hybrid"], "prior")
    with np.load(io.BytesIO(read(folder/"CASES.npz",receipt["cases"])),allow_pickle=False) as z:
        archived = z["es"]
    require(archived.shape == (n,2,3,3) and np.isfinite(archived).all(), "prior ES")
    groups = np.array([r["category"] for r in rows])
    require(len(set(groups)) == 37 and len({r["member"] for r in rows}) == n, "roster")
    es, credits = (np.empty((n,2,3,2,4)) for _ in range(2))
    outside = np.zeros(4,dtype=np.int64)
    cursor = 0
    require({folder / g["file"] for g in receipt["shards"]} == set((folder/"shards").iterdir()), "shards")
    for j, g in enumerate(receipt["shards"]):
        l,u = g["start"],g["end"]
        require(l == cursor < u <= n and g["file"] == f"shards/part-{j:04d}.npz", "shard order")
        with np.load(io.BytesIO(read(folder/g["file"],g["sha256"])),allow_pickle=False) as z:
            truth = z["truth"]
            require(truth.shape == (u-l,2,48,48,3), "truth")
            for tiles,row in zip(truth,rows[l:u],strict=True):
                require([digest(a.tobytes()) for a in tiles] == row["tiles"], "tile")
            point = z["direct"].reshape(-1,48,48,3)
            flow, bank = (z[k].reshape(-1,8,48,48,3) for k in ("flow","residual"))
        y = np.repeat(truth.reshape(-1,48,48,3),3,axis=0)
        # Keep the Gram matrices and temporary float64 images bounded.
        for k in range(0,len(y),12):
            sl = slice(k,k+12)
            a,b,c = scoring.score(flow[sl],bank[sl],point[sl],y[sl])
            es[l:u].reshape(-1,2,4)[sl] = a
            credits[l:u].reshape(-1,2,4)[sl] = b
            outside += c.sum(axis=0)
        cursor = u
    require(cursor == n and np.isfinite(es).all(), "incomplete")
    error = float(np.max(np.abs(es[:,:,:,1,0]-archived[:,:,:,2])))
    require(error <= 1e-11, "FF vs hybrid")
    return groups, archived, es, credits, outside/(n*6*8*48*48*3), error


def analyze(labels, archived, es, credits, outside, error):
    groups = [np.flatnonzero(labels==c) for c in sorted(set(labels))]
    avg = lambda x: np.mean([x[g].mean(axis=0) for g in groups],axis=0)
    effects = scoring.effects(es)
    old = archived[...,:2]-archived[...,[2]]
    per_fit = avg(effects.mean(axis=1))
    original = avg(old.mean(axis=1))
    leave = lambda x: ((x.sum(axis=0)-x)/2).tolist()
    rng = np.random.Generator(np.random.PCG64(3319))
    sims = np.zeros((10000,2,5))
    photo = effects.mean((1,2))
    for g in groups:
        ix = rng.integers(0,len(g),size=(10000,len(g)))
        for i in range(0,len(ix),250):
            sims[i:i+250] += photo[g[ix[i:i+250]]].mean(axis=1)
    ci = np.percentile(sims/len(groups),[2.5,97.5],axis=0,method="linear")
    return dict(n=len(labels),cases=len(labels)*6,breeds=len(groups),fits=[11,29,47],
        regimes=["unbounded","returned_RGB8"],cells=["FF","FE","EF","EE"],
        effects=["shape","scale","EE-FF","EF-FF","EE-FE"],primary="returned_RGB8 EF-FF",
        means=avg(es.mean((1,2))).tolist(),credits=avg(credits.mean((1,2))).tolist(),
        effects_mean=avg(photo).tolist(),lower_upper=ci.tolist(),by_fit=per_fit.tolist(),
        leave_fit_out=leave(per_fit),original_gains_order=["flow-hybrid","empirical-hybrid"],
        original_by_fit=original.tolist(),original_leave_fit_out=leave(original),
        outside_fraction=outside.tolist(),zero_native_spread=int((credits[...,0,[0,3]]==0).sum()),
        max_archived_difference=error)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    require(not args.out.exists(), "new output required")
    start = time.process_time()
    read(Path(scoring.__file__), "6e16ec9310c09d649c75569e3504c1ea6007dd23f0d14a70e45e712af52f108e")
    scoring.self_test()
    result = analyze(*sources(args.archive))
    result["cpu_seconds"] = time.process_time()-start
    with args.out.open("x") as dest:
        json.dump(result,dest,indent=2,allow_nan=False)
        dest.write("\n")
    print(result["effects_mean"][1][3], [row[1][3] for row in result["lower_upper"]])
