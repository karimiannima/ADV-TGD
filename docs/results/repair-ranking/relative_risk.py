"""Sensitivity to patch error measured relative to visible contrast."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import boundary_control
import flow_risk
from selective_risk import PARENTS, bound_file, ordered, require, resampled, risks


def contrast(window):
    frame = np.ones((56, 56), bool)
    frame[4:-4, 4:-4] = False
    rgb = window[frame].astype(float)
    return np.sqrt(np.mean((rgb-rgb.mean(0))**2))


def cases(folder, study):
    first, raw, labels = boundary_control.extract(folder, study)
    second, loss, other = flow_risk.extract(folder, study)
    np.testing.assert_array_equal(first[:, :, [0, 2]], second[:, :, 1:])
    np.testing.assert_array_equal(labels, other)
    np.testing.assert_allclose(raw[..., 0], loss, rtol=0, atol=1e-12)
    scores = np.concatenate([first[:, :, [1]], second], axis=2)
    parent = json.loads(bound_file(folder/"VERIFIED.json", PARENTS[study][0]))
    roster = json.loads(bound_file(folder/"ROSTER.json", parent["roster"]))
    path = folder/"test.npy"
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest()==roster["array_sha256"]["test"], "array")
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    scale = np.array([[contrast(image[y-4:y+52, x-4:x+52]) for y,x in row["coords"]]
                      for image, row in zip(images, roster["test"], strict=True)])
    return scores, loss, labels, np.repeat(np.maximum(scale, 1.), 3, axis=1), int((scale<1.).sum())


def contrasts(x):
    return x[..., [0,0,1,1]] - x[..., [2,3,2,3]]


def analysis(scores, loss, labels, scale, floor, study):
    relative = loss / scale
    n = len(labels)
    raw = risks(scores, loss, 80).mean(0)
    norm = risks(scores, relative, 80)
    old = json.loads((Path(flow_risk.__file__).parent/"results.json").read_text())
    ref = old["selective_risk"][study]["risks"][0]
    np.testing.assert_allclose(raw, [ref, *old["flow_risk"][study]["risk"]], rtol=0, atol=1e-10)
    rng = np.random.Generator(np.random.PCG64({"DTD":3917, "Pet":3919}[study]))
    counts = np.zeros((10000, n), np.int16)
    for group in sorted(set(labels)):
        ix = np.flatnonzero(labels==group)
        rows = rng.integers(0, len(ix), size=(10000, len(ix)))
        np.add.at(counts, (np.arange(10000)[:, None], ix[rows]), 1)
    order = ordered(scores)
    sims, extra = [], []
    for i in range(0, 10000, 96):
        w = counts[i:i+96]
        sims.append(contrasts(resampled(relative, order, w, n*80//100)))
        pair = resampled(loss, order[:, :, [0, 3]], w, n*80//100)
        extra.append(pair[:, 0]-pair[:, 1])
    return dict(n=n, floored=floor, rules=["variation","distance","boundary","visible"],
                absolute=raw.tolist(), normalized=norm.mean(0).tolist(),
                by_fit=norm.reshape(2, 3, 4).mean(0).tolist(),
                gains=contrasts(norm.mean(0)).tolist(),
                limits=np.percentile(np.concatenate(sims), [0.3125,99.6875], axis=0,
                                     method="linear").tolist(),
                absolute_gain=float(raw[0]-raw[3]),
                absolute_limits=np.percentile(np.concatenate(extra), [1.25,98.75],
                                              method="linear").tolist())


def fixture():
    w = np.empty((56,56,3), np.uint8)
    w[:] = [10, 35, 60]
    w[4:-4,4:-4] = 255
    require(contrast(w)==0., "hidden pixels or DC leaked")
    w[:28] = [16,41,66]
    np.testing.assert_equal(contrast(w), 3.)
    np.testing.assert_equal(contrasts(np.array([2,3,5,8])), [-3,-6,-2,-5])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--study", choices=PARENTS)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    fixture()
    if not args.study:
        print("PASS: hidden patch, DC offsets, frame normalization and signs")
    else:
        require(args.out and not args.out.exists(), "new output required")
        start = time.process_time()
        data = analysis(*cases(args.archive, args.study), args.study)
        data["cpu_seconds"] = time.process_time()-start
        with args.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        print(data)
