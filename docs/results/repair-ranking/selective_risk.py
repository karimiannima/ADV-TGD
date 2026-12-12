"""Rank saved direct repairs by six truth-free warning rules. No inference."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np

PARENTS = {
    "DTD": ("e717f7c6809a1f97041880faee12fffda230ea40577d1422b7bf4322ffc726c2", 1752, 47, 3217),
    "Pet": ("63c8fcb62e0b9c56fe30b6a47dfaa0a1d436af74b085cf1c218ebc418cfe562a", 3623, 37, 3219),
}
RULES = ("flow", "empirical", "ring", "seam", "direct_contrast", "refit")
FITS = (11, 29, 47)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bound_file(file, digest):
    payload = file.read_bytes()
    require(sha(payload) == digest, file.name)
    return payload


def scatter(x, axis):
    # Sum squared pair distances without constructing all pairs.
    x = x.astype(np.int64)
    return x.shape[axis] * np.square(x).sum(axis) - np.square(x.sum(axis))


def warnings(point, draws, bank, window):
    """Single mask: point [fit,H,W,3], draws and bank [fit,8,H,W,3]."""
    ring = np.ones((56, 56), bool)
    ring[4:-4, 4:-4] = False
    texture = scatter(window[ring], 0).sum()
    sides = np.concatenate((window[3, 4:-4], window[-4, 4:-4],
                            window[4:-4, 3], window[4:-4, -4]))
    patch = np.concatenate((point[:, 0], point[:, -1], point[:, :, 0], point[:, :, -1]), axis=1)
    seam = np.square(patch.astype(np.int64) - sides).sum((1, 2))
    variation = scatter(point.reshape(3, -1, 3), 1).sum(1)
    disagreement = scatter(point, 0).sum()
    return np.column_stack([scatter(z, 1).sum((1, 2, 3)) for z in (draws, bank)] +
                           [np.full(3, texture), seam, variation, np.full(3, disagreement)])


def cases(folder, name):
    pin, n, classes, _ = PARENTS[name]
    check = json.loads(bound_file(folder / "VERIFIED.json", pin))
    require(check["status"] == "PASS" and check["seeds"] == list(FITS), "previous run")
    roster = json.loads(bound_file(folder / "ROSTER.json", check["roster"]))
    array = folder / "test.npy"
    with array.open("rb") as src:
        require(hashlib.file_digest(src, "sha256").hexdigest() == roster["array_sha256"]["test"], "array")
    images = np.load(array, mmap_mode="r", allow_pickle=False)
    rows = roster["test"]
    labels = np.array([row["category"] for row in rows])
    require(len(rows) == len({row["member"] for row in rows}) == n and
            len(set(labels)) == classes and images.shape == (n, 160, 160, 3)
            and images.dtype == np.uint8, "roster")
    scores = np.empty((n, 2, 3, 6), np.int64)
    errors = np.empty((n, 2, 3), float)
    cursor = 0
    shards = check["shards"]
    require({folder / g["file"] for g in shards} == set((folder / "shards").iterdir()), "inventory")
    for j, g in enumerate(shards):
        lo, hi = g["start"], g["end"]
        require(lo == cursor < hi <= n and g["file"] == f"shards/part-{j:04d}.npz", "order")
        raw = bound_file(folder / g["file"], g["sha256"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            t, p, f, b = (z[key] for key in ("truth", "direct", "flow", "residual"))
        require(t.shape == (hi-lo, 2, 48, 48, 3) and p.shape == (hi-lo, 2, 3, 48, 48, 3)
                and f.shape == b.shape == (hi-lo, 2, 3, 8, 48, 48, 3)
                and all(x.dtype == np.uint8 for x in (t,p,f,b)), "schema")
        for i, row in enumerate(rows[lo:hi]):
            image = images[lo+i]
            require(sha(image.tobytes()) == row["crop_sha256"] and len(row["coords"]) == 2, "photo")
            for v, (y,x) in enumerate(row["coords"]):
                window = image[y-4:y+52,x-4:x+52].copy()
                require(window.shape == (56,56,3) and sha(t[i,v].tobytes()) == row["tiles"][v]
                        and np.array_equal(t[i,v], window[4:-4,4:-4]), "tile")
                window[4:-4,4:-4] = 0
                scores[lo+i,v] = warnings(p[i,v], f[i,v], b[i,v], window)
        errors[lo:hi] = np.sqrt(np.square(p.astype(float)-t[:,:,None]).mean((-1,-2,-3)))
        cursor = hi
    require(cursor == n and np.all(scores >= 0) and np.isfinite(errors).all(), "incomplete")
    return scores.reshape(n,6,6), errors.reshape(n,6), labels


def ordered(scores):
    return np.argsort(scores, axis=0, kind="stable")


def risks(scores, errors, percent):
    n = len(errors)*percent//100
    k = ordered(scores)[:n]
    return np.take_along_axis(errors[...,None], k, axis=0).mean(0)


def resampled(errors, order, multiplicity, keep):
    # Counts are drawn once per photo. Rerank the sampled batch, including
    # copies at the last retained rank, instead of bootstrapping a fixed subset.
    out = np.zeros((len(multiplicity), order.shape[2]))
    for j in range(order.shape[1]):
        for m in range(order.shape[2]):
            idx = order[:,j,m]
            w = multiplicity[:,idx]
            remaining = keep - np.cumsum(w, axis=1, dtype=np.int32)
            selected = np.minimum(w, np.maximum(remaining + w, 0))
            out[:,m] += np.einsum("ij,j->i", selected, errors[idx,j])
    return out / (keep*order.shape[1])


def bootstrap(scores, errors, groups, seed):
    n, b = len(scores), 10000
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = np.empty((b,n),np.int16)
    for g in groups:
        k = len(g)
        ix = rng.integers(0,k,size=(b,k))
        counts[:,g] = np.bincount((ix + k*np.arange(b)[:,None]).ravel(), minlength=b*k).reshape(b,k)
    order = ordered(scores)
    sim = np.concatenate([resampled(errors,order,counts[i:i+96],n*80//100) for i in range(0,b,96)])
    return np.percentile(sim[:,1:] - sim[:,[0]], [0.25,99.75], axis=0, method="linear")


def analyze(scores, errors, labels, seed):
    groups = [np.flatnonzero(labels == c) for c in sorted(set(labels))]
    by_batch = risks(scores, errors, 80)
    risk = by_batch.mean(0)
    interval = bootstrap(scores, errors, groups, seed)
    grouped = np.average([risks(scores[g], errors[g], 80).mean(0) for g in groups],
                         weights=[len(g)*80//100 for g in groups],axis=0)
    return dict(n=len(labels), retained=len(labels)*80//100, categories=len(groups),
                rules=RULES, risks=risk.tolist(), control_minus_flow=(risk[1:]-risk[0]).tolist(),
                ci_lower_upper=interval.tolist(), random=float(errors.mean()),
                oracle=float(np.sort(errors,axis=0)[:len(labels)*80//100].mean()),
                fit_risks=by_batch.reshape(2,3,6).mean(0).tolist(),
                mask_risks=by_batch.reshape(2,3,6).mean(1).tolist(),
                within_category=grouped.tolist(),
                category_retained=sum(len(g)*80//100 for g in groups),
                secondary={str(k):risks(scores,errors,k).mean(0).tolist() for k in (60,90)})


def fixtures():
    rng = np.random.default_rng(8)
    img = lambda s: rng.integers(0,256,s,dtype=np.uint8)
    p, f, b, w = [img(s) for s in ((3,48,48,3),(3,8,48,48,3),(3,8,48,48,3),(56,56,3))]
    a = warnings(p,f,b,w)
    w[4:-4,4:-4] ^= 255
    np.testing.assert_array_equal(a,warnings(p,f,b,w))
    np.testing.assert_array_equal(a[:,0],sum(((f[:,i].astype(np.int64)-f[:,j])**2).sum((1,2,3))
                                               for i in range(8) for j in range(i)))
    s = np.array([2,1,1,3,7])[:,None,None]
    e = np.array([1,2,8,4,10])[:,None]
    np.testing.assert_array_equal(risks(s,e,20),[[2]])
    z = resampled(e,ordered(s),np.array([[0,2,3,0,0],[0,0,0,1,4]]),4)
    np.testing.assert_allclose(z,[[5],[8.5]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=PARENTS)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    fixtures()
    if args.study is None:
        print("PASS: concealment, scatter, stable ties and resampled cutoffs")
    else:
        start = time.process_time()
        require(args.archive and args.out and not args.out.exists(), "archive and new output required")
        s,e,l = cases(args.archive, args.study)
        result = analyze(s,e,l,PARENTS[args.study][-1])
        result.update(study=args.study, cpu_seconds=time.process_time()-start,
                      scorer_sha256=sha(Path(__file__).read_bytes()))
        with args.out.open("x") as dest:
            json.dump(result,dest,indent=2,allow_nan=False)
            dest.write("\n")
        print(args.study,result["risks"],result["control_minus_flow"],result["ci_lower_upper"])
