"""Check public aggregate consistency or compare against authorized archive replays."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = [[cell.strip().replace("**", "") for cell in line.split("|")[1:-1]]
        for name in ("README.md", "sensitivity.md")
        for line in (HERE / name).read_text().splitlines() if line.startswith("|")]


def check_row(label, expected, column=None):
    row, = [cells[1:] for cells in ROWS if cells[0] == label]
    actual = row if column is None else [row[column]]
    if actual != expected:
        raise ValueError(f"{label}: printed {actual}, expected {expected}")


def interval(gain, bounds, precision):
    low, high = bounds
    if low > high:
        raise ValueError("reversed interval")
    return f"{gain:.{precision}f} [{low:.{precision}f}, {high:.{precision}f}]"


def same(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=0, equal_nan=False)


def replay(public, actual):
    if isinstance(public, dict):
        for key, entry in public.items():
            replay(entry, actual[key])
    elif isinstance(public, str) or (isinstance(public, list) and isinstance(public[0], str)):
        if public != actual:
            raise ValueError("changed metadata")
    else:
        same(public, actual)


def ranking(data, study):
    a, b, c = (data[k][study] for k in ("selective_risk","boundary_control","flow_risk"))
    n = {"Pet":3623,"DTD":1752}[study]
    same([a["n"],b["n"],c["n"],a["retained"]],[n,n,n,n*80//100])
    r, core, alt = map(np.array,(a["risks"],b["risk"],c["risk"]))
    same(np.mean(a["fit_risks"],axis=0),r)
    same(np.mean(a["mask_risks"],axis=0),r)
    same(np.mean(b["by_fit"],axis=1),core)
    same(np.mean(c["by_fit"],axis=0),alt)
    same(r[[3,0]],core[0,:2])
    same(core[0,[0,2]],alt[1:])
    same(a["control_minus_flow"],r[1:]-r[0])
    same(b["centered_control_minus_seam"],core[2,1:]-core[2,0])
    same(c["proxy_minus_control"],alt[0]-alt[1:])
    same(c["vs_dispersion"],alt[0]-r[0])
    band = data["review_band"][study]
    same(band["cuts"],[n*p//100 for p in (70,80,90)])
    x = np.array(band["mean"])
    same(x,np.mean(band["by_fit"],axis=0))
    same(x[0],r[3])
    same(x[[0,2]]-x[1],band["gains"])
    same(x[0]-x[4],band["oracle_headroom"])
    print(f"{study}: retained {a['retained']}/{n} in each batch")
    col = ("DTD", "Pet").index(study)
    for label, value in (
        ("Random ranking (expectation)", a["random"]),
        ("Variation among eight direct + empirical draws", r[1]),
        ("Variation among eight flow draws", r[0]),
        ("Disagreement across three direct fits", r[5]),
        ("Contrast inside direct patch", r[4]),
        ("Contrast in four-pixel visible frame", r[2]),
        ("Mismatch across the repair boundary", r[3]),
        ("Visible edge only (follow-up)", alt[2]),
        ("Mean distance of flow draws to the direct point (follow-up)", alt[0]),
        ("Oracle ranking by true error (unavailable at deployment)", a["oracle"]),
    ):
        check_row(label, [f"{value:.2f}"], col)
    for label, source, key, direction, j in (
        ("Full patch: flow variation minus boundary", a, "control_minus_flow", -1, 2),
        ("Centered core: flow variation minus boundary", b, "centered_control_minus_seam", 1, 0),
        ("Centered core: visible edge minus boundary", b, "centered_control_minus_seam", 1, 1),
        ("Full patch: flow distance to direct minus boundary", c, "proxy_minus_control", 1, 0),
        ("Full patch: flow distance to direct minus visible edge", c, "proxy_minus_control", 1, 1),
        ("Continue with boundary alone", band, "gains", 1, 0),
        ("Uniform random selection, expectation", band, "gains", 1, 1),
    ):
        # Bounds are rows, contrasts are columns. Negating also exchanges endpoints.
        ci = np.array(source["ci_lower_upper"])[:, j]
        cell = interval(direction * source[key][j], direction * ci[::direction],
                        3 if source is band else 2)
        check_row(label, [cell], col)
        print(f"  {label}: {cell}")
    for fit, row in zip((11, 29, 47, "mean"), [*band["by_fit"], x], strict=True):
        check_row(f"{study} {fit}", [f"{v:.3f}" for v in row])


def matched(p):
    ff, fe, ef, ee = np.array(p["means"]).T
    diff = np.stack(((ef-ff+ee-fe)/2,(fe-ff+ee-ef)/2,ee-ff,ef-ff,ee-fe),axis=1)
    same(diff,p["effects_mean"])
    same(np.mean(p["by_fit"],axis=0),diff)
    credit = np.array(p["credits"])[0]
    same(credit[:2],credit[2:])
    for key,out in (("by_fit","leave_fit_out"),("original_by_fit","original_leave_fit_out")):
        fits = np.array(p[key])
        same((fits.sum(0)-fits)/2,p[out])
    prior = json.loads((HERE.parent/"conditional-flow-pet-hybrid.json").read_bytes())["aggregate"]
    same([prior["per_fit"][str(s)] for s in p["fits"]],p["original_by_fit"])
    same(ff[1],prior["means"][2])
    for label, gains in (
        ("Against original empirical ensemble", np.array(p["original_by_fit"])[:, 1]),
        ("Against spread-matched, recentered empirical", np.array(p["by_fit"])[:, 1, 3]),
    ):
        check_row(label, [f"{v:.6f}" for v in [*gains, gains.mean()]])
    for fit, cells in zip(p["fits"], p["by_fit"], strict=True):
        check_row(str(fit), [f"{v:+.6f}" for v in cells[1][:3]])
    low, high = np.array(p["lower_upper"])[:, 1, 3]
    if f"[{low:.6f}, {high:.6f}]" not in (HERE / "README.md").read_text():
        raise ValueError("Pet spread-matched interval not reported")
    print("Pet matched EF-FF:",diff[1,3],np.array(p["lower_upper"])[:,1,3])


def sensitivity(data, extra):
    s = extra["rendered_spread"]
    pet = data["pet_spread"]
    same(s["n"], 3623)
    same(s["credits"][:2], [pet["credits"][1][0]]*2)
    same(s["scores"][0], pet["means"][1][0])
    same(s["gains"], np.subtract(s["scores"][1:], s["scores"][0]))
    same(s["gains"], np.mean(s["by_fit"], axis=0))
    if s["max_gap"][0] > 1e-11 or min(np.array(s["by_fit"])[:, 0]) <= 0:
        raise ValueError("recheck returned credit")
    for title, es, credit in (
        ("Hybrid", s["scores"][0], s["credits"][0]),
        ("Empirical, matched before rendering", pet["means"][1][2], pet["credits"][1][2]),
        ("Empirical, matched in expectation after rendering", s["scores"][1], s["credits"][1]),
        ("Empirical, nearest returned credit", s["scores"][2], s["credits"][2]),
    ):
        gain = "reference" if title == "Hybrid" else f"{es-s['scores'][0]:.6f}"
        check_row(title, [f"{v:.6f}" for v in (es, credit, es+credit)] + [gain])
    note = " ".join((HERE / "sensitivity.md").read_text().split())
    if interval(s["gains"][0], s["primary_limits"], 6) not in note:
        raise ValueError("check matched lottery interval")
    for col, study in enumerate(("DTD", "Pet")):
        a = extra["relative_risk"][study]
        risk = np.array(a["normalized"])
        same(risk, np.mean(a["by_fit"], axis=0))
        same(a["gains"], risk[[0,0,1,1]]-risk[[2,3,2,3]])
        same(a["absolute"], [data["selective_risk"][study]["risks"][0],
                             *data["flow_risk"][study]["risk"]])
        same(a["absolute_gain"], a["absolute"][0]-a["absolute"][3])
        if interval(a["absolute_gain"], a["absolute_limits"], 2) not in note:
            raise ValueError("check absolute sensitivity interval")
        for j, label in enumerate(("Variation minus boundary", "Variation minus visible edge",
                                   "Distance minus boundary", "Distance minus visible edge")):
            check_row(label, [interval(a["gains"][j], np.array(a["limits"])[:, j], 5)], col)


def check_summary(data, simulation, extra):
    from tail_precision import SEEDS, tail_mass

    note = " ".join((HERE / "README.md").read_text().split())
    overview = (HERE.parent / "redesign-evidence.md").read_text()
    pet = data["pet_spread"]
    dtd, pets = [-data["selective_risk"][k]["control_minus_flow"][2] for k in ("DTD", "Pet")]
    for token in (f"{dtd:.2f} RGB8 levels on DTD and {pets:.2f} on Pet",
                  f"{pet['effects_mean'][1][3]:.6f}** energy-score gain",
                  f"left **{extra['rendered_spread']['gains'][0]:.6f}**",
                  f"spread term on fit 47 ({pet['by_fit'][2][1][1]:.6f})"):
        if token not in overview:
            raise ValueError(f"missing overview evidence: {token}")
    for name, study in data["review_band"].items():
        lower, upper = study["ci_lower_upper"]
        if lower[1] <= 0 or (name == "DTD" and upper[0] >= 0) or (
                name == "Pet" and not lower[0] <= 0 <= upper[0]):
            raise ValueError("recheck the reported band decisions")
    same(simulation["seeds"], SEEDS)
    same(simulation["ranks"], [[550, 701], [99300, 99451]])
    same(simulation["outside_mass"], tail_mass())
    blocks = np.array(simulation["block_limits"])
    limits = np.array(simulation["pooled_limits"])
    lo, hi = np.array(simulation["brackets"]).transpose(1, 0, 2)
    if (simulation["outside_mass"] >= 0.0025 or blocks.shape != (10, 2, 2)
            or not np.all((lo <= limits) & (limits <= hi))
            or np.count_nonzero(blocks[:, 0, 1] < 0) != 1 or lo[0, 1] <= 0 or hi[1, 0] >= 0):
        raise ValueError("recheck simulation sensitivity")
    for i, j, prefix in ((0, 1, "simulation bracket"), (1, 0, "bracket")):
        text = f"{limits[i,j]:+.4f} ({prefix} {lo[i,j]:+.4f} to {hi[i,j]:+.4f})"
        if text not in note:
            raise ValueError(f"missing simulation check: {text}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--replay",type=Path)
    args = cli.parse_args()
    public = json.loads((HERE/"results.json").read_bytes())
    for study in ("DTD","Pet"):
        ranking(public,study)
    matched(public["pet_spread"])
    simulation = json.loads((HERE / "tail-precision.json").read_bytes())
    extra = json.loads((HERE / "sensitivity.json").read_bytes())
    sensitivity(public, extra)
    check_summary(public, simulation, extra)
    if args.replay:
        replay(simulation, json.loads((args.replay / "tail-precision.json").read_bytes()))
        for key, value in (public | extra).items():
            if key in ("pet_spread", "rendered_spread"):
                replay(value,json.loads((args.replay/f"{key}.json").read_bytes()))
            else:
                for study, report in value.items():
                    path = args.replay/f"{key}-{study}.json"
                    replay(report,json.loads(path.read_bytes()))
        print("PASS: every published field agrees with supplied replay outputs")
    else:
        print("PASS: aggregate arithmetic only, not raw risk or interval reconstruction")
