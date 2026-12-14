"""Independent local recomputation of full BraTS test metrics from saved masks.

Reads pulled-back artifacts (outputs/brats_full_pullback_dec14/outputs/runs/<run>),
recomputes WT/TC/ET Dice, HD95 and ASSD per case from pred_masks_test vs local GT,
compares aggregates to stored brats_eval_fulltest.json, and summarises STD vs MDP.
HD95/ASSD share surface-distance arrays (same definitions as metrics/metrics.py).
"""
import json, pathlib, statistics
import numpy as np
import nibabel as nib
from scipy import ndimage

ROOT = pathlib.Path("outputs/brats_full_pullback_dec14/outputs/runs")
GTROOT = pathlib.Path("data/raw/BraTS2024")
REGIONS = {"WT": [1, 2, 3, 4], "TC": [1, 3, 4], "ET": [3]}
RUNS = ["brats_unet3d_s42", "brats_unet3d_mdp0.3_s42",
        "brats_unet3d_s43", "brats_unet3d_mdp0.3_s43",
        "brats_unet3d_s44", "brats_unet3d_mdp0.3_s44",
        "brats_unet3d_s45", "brats_unet3d_mdp0.3_s45"]


def surf(a):
    return a & ~ndimage.binary_erosion(a)


def hd95_assd(pmask, gmask):
    if not pmask.any() and not gmask.any():
        return 0.0, 0.0
    if not pmask.any() or not gmask.any():
        return float("nan"), float("nan")
    ps, gs = surf(pmask), surf(gmask)
    d1 = ndimage.distance_transform_edt(~gs)[ps]
    d2 = ndimage.distance_transform_edt(~ps)[gs]
    all_d = np.concatenate([d1.ravel(), d2.ravel()])
    return float(np.percentile(all_d, 95)), float(0.5 * (d1.mean() + d2.mean()))


def load_nii(p):
    return np.asarray(nib.load(str(p)).dataobj)


out = {"runs": {}}
per_run_case = {}
for run in RUNS:
    rdir = ROOT / run
    stored = json.loads((rdir / "brats_eval_fulltest.json").read_text())["full"]["aggregate"]
    cases = json.loads((rdir / "brats_eval_fulltest.json").read_text())["full"]["per_case"]
    rec = {r: {"dice": [], "hd95": [], "assd": []} for r in REGIONS}
    per_case = {}
    for c in cases:
        cid = c["case_id"]
        gt = load_nii(GTROOT / cid / f"{cid}-seg.nii").astype(np.int64)
        pred = load_nii(rdir / "pred_masks_test" / f"{cid}_pred.nii").astype(np.int64)
        assert pred.shape == gt.shape, (run, cid, pred.shape, gt.shape)
        entry = {}
        for rname, labs in REGIONS.items():
            p = np.isin(pred, labs); g = np.isin(gt, labs)
            if not p.any() and not g.any():
                dice = 1.0
            else:
                dice = 2 * np.logical_and(p, g).sum() / (p.sum() + g.sum())
            h, a = hd95_assd(p, g)
            rec[rname]["dice"].append(float(dice)); rec[rname]["hd95"].append(h); rec[rname]["assd"].append(a)
            entry[rname] = {"dice": float(dice), "hd95": h, "assd": a}
        per_case[cid] = entry
    agg = {}
    for rname in REGIONS:
        agg[rname] = {
            "dice_mean": float(np.nanmean(rec[rname]["dice"])),
            "hd95_mean": float(np.nanmean(rec[rname]["hd95"])),
            "assd_mean": float(np.nanmean(rec[rname]["assd"])),
        }
    agg["mean_wt_tc_et_dice"] = float(np.mean([agg[r]["dice_mean"] for r in REGIONS]))
    diffs = {r: abs(agg[r]["dice_mean"] - stored[r]["dice_mean"]) for r in REGIONS}
    hdiffs = {r: abs(agg[r]["hd95_mean"] - stored[r]["hd95_mean"]) for r in REGIONS}
    out["runs"][run] = {"aggregate_recomputed": agg, "stored": stored,
                        "dice_abs_diff": diffs, "hd95_abs_diff": hdiffs}
    per_run_case[run] = per_case
    print(run, "dice diffs", {k: round(v, 8) for k, v in diffs.items()},
          "hd95 diffs", {k: round(v, 6) for k, v in hdiffs.items()}, flush=True)

# Arm summaries: mean +- SD across seeds (per-seed aggregates)
arms = {"STD": [r for r in RUNS if "mdp" not in r], "MDP": [r for r in RUNS if "mdp" in r]}
out["arms"] = {}
for arm, runs in arms.items():
    s = {}
    for rname in REGIONS:
        for metric in ("dice_mean", "hd95_mean", "assd_mean"):
            key = rname + "_" + metric
            vals = [out["runs"][r]["aggregate_recomputed"][rname][metric] for r in runs]
            s[key] = {"mean": float(statistics.mean(vals)), "sd": float(statistics.pstdev(vals)),
                      "per_seed": vals}
    vals = [out["runs"][r]["aggregate_recomputed"]["mean_wt_tc_et_dice"] for r in runs]
    s["overall_dice"] = {"mean": float(statistics.mean(vals)), "sd": float(statistics.pstdev(vals)), "per_seed": vals}
    out["arms"][arm] = s

# Paired seed differences (MDP - STD) and case-level paired comparison (seed-averaged per case)
out["paired_seed_diffs_mdp_minus_std"] = {}
for rname in REGIONS:
    ds = []
    for seed in (42, 43, 44, 45):
        a = out["runs"][f"brats_unet3d_s{seed}"]["aggregate_recomputed"][rname]["dice_mean"]
        b = out["runs"][f"brats_unet3d_mdp0.3_s{seed}"]["aggregate_recomputed"][rname]["dice_mean"]
        ds.append(b - a)
    out["paired_seed_diffs_mdp_minus_std"][rname] = ds

rng = np.random.default_rng(42)
case_ids = sorted(next(iter(per_run_case.values())).keys())
out["case_level_paired"] = {}
for rname in REGIONS:
    diffs = []
    for cid in case_ids:
        std_mean = np.mean([per_run_case[f"brats_unet3d_s{s}"][cid][rname]["dice"] for s in (42, 43, 44, 45)])
        mdp_mean = np.mean([per_run_case[f"brats_unet3d_mdp0.3_s{s}"][cid][rname]["dice"] for s in (42, 43, 44, 45)])
        diffs.append(mdp_mean - std_mean)
    diffs = np.array(diffs)
    boots = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(2000)]
    out["case_level_paired"][rname] = {
        "mean_diff_mdp_minus_std": float(diffs.mean()),
        "bootstrap_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n_cases": len(diffs),
    }

max_dice_diff = max(max(v["dice_abs_diff"].values()) for v in out["runs"].values())
max_hd_diff = max(max(v["hd95_abs_diff"].values()) for v in out["runs"].values())
out["max_abs_dice_diff_vs_stored"] = max_dice_diff
out["max_abs_hd95_diff_vs_stored"] = max_hd_diff
dest = pathlib.Path("research_documentation/evidence/brats_full_recompute.json")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=2))
print("MAX dice diff", max_dice_diff, "MAX hd95 diff", max_hd_diff)
print("ARMS", json.dumps(out["arms"], indent=1)[:2000])
print("CASE-LEVEL", json.dumps(out["case_level_paired"], indent=1))
print("wrote", dest)
