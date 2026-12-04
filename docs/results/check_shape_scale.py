"""Rebuild the spread-matched point estimates from public category summaries."""
import json
import math
from pathlib import Path
from statistics import fmean


def effects(row):
    ff, fe, ef, ee = row
    return [(ef-ff + ee-fe)/2, (fe-ff + ee-ef)/2, ee-ff, ef-ff, ee-fe]


def same(a, b):
    if len(a) != len(b) or not all(math.isclose(x,y,rel_tol=0,abs_tol=1e-12) for x,y in zip(a,b)):
        raise ValueError("Aggregate mismatch")


def main():
    with Path(__file__).with_name("shape-scale-summary.json").open() as f:
        result=json.load(f)
    if result["cell_order"] != ["FF","FE","EF","EE"] or result["regimes"] != ["unbounded","returned_rgb8"]:
        raise ValueError("Unknown cell order")
    for cohort, d in result["datasets"].items():
        rows=d["per_category"]
        if len(rows)!=d["categories"] or sum(r["n"] for r in rows.values())!=d["n"]:
            raise ValueError("Invalid category counts")
        for regime,label in enumerate(result["regimes"]):
            cells=[fmean(r["means"][regime][j] for r in rows.values()) for j in range(4)]
            diff=effects(cells)
            same(cells,d["means"][regime])
            same(diff,d["effects"][regime])
            same([diff[0]+diff[1]],[diff[2]])
            print(f"{cohort} {label}: shape {diff[0]:+.6f}, spread {diff[1]:+.6f}, total {diff[2]:+.6f}")
            credit = effects(d["credit_means"][regime])
            for j, desc in ((0, "both targets"), (3, "flow target"), (4, "empirical target")):
                distance = diff[j] + credit[j]
                print(f"  {desc}: distance {distance:+.6f}, credit contribution {-credit[j]:+.6f}")
    print("Checked category-weighted point estimates, not private photo resampling.")


def rgb_fixture():
    import numpy as np
    from shape_scale import effects as all_effects, score
    p = np.full((1,1,1,3),128,np.uint8)
    y = p.copy()
    y[...,0] = 148
    draws = []
    for channel in (0,1):
        x = np.repeat(p[:,None],8,axis=1)
        x[:,:4,...,channel] = 108
        x[:,4:,...,channel] = 148
        draws.append(x)
    s, c, _ = score(*draws,p,y)
    np.testing.assert_allclose(all_effects(s)[...,0], 20*(math.sqrt(2)-1)/(255*math.sqrt(3)), atol=1e-13)
    np.testing.assert_allclose(all_effects(c), 0, atol=1e-13)
    print("PASS: direction-aligned draws win with a known nonzero shape effect at equal credit")


if __name__ == "__main__":
    import sys
    if sys.argv[1:]==["--rgb-fixture"]:
        rgb_fixture()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("usage: check_shape_scale.py [--rgb-fixture]")
