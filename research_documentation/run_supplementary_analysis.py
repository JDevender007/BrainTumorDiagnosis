"""Supplementary-run analysis (2026-12-14 batch): dedup companions, 3-seed baseline
means, BraTS ablation case-level bootstrap, reduced-data recompute check.
Inputs: outputs/brats_extra_pullback_dec14 (new runs), outputs/runs (s42 baselines),
outputs/brats_full_pullback_dec14 (ablation JSONs), outputs/research_selective/dedup_flags.npz.
Output: research_documentation/evidence/brats_supplementary.json
"""
import json, pathlib, statistics
import numpy as np
import nibabel as nib
from scipy import ndimage

EXTRA = pathlib.Path("outputs/brats_extra_pullback_dec14/outputs/runs")
MAIN = pathlib.Path("outputs/runs")
FULL = pathlib.Path("outputs/brats_full_pullback_dec14/outputs/runs")
overlap = np.load("outputs/research_selective/dedup_flags.npz")["overlap"]
keep = ~overlap
assert keep.sum() == 598 and len(keep) == 1000

out = {"brisc_supplementary": {}, "baselines_3seed": {}, "ablation_case_level": {}, "brats_reduced": {}}

# --- BRISC supplementary: full acc (verify vs metrics.json) + dedup acc ---
brisc_dirs = sorted([d for d in EXTRA.iterdir() if d.name.startswith("brisc_")])
for d in brisc_dirs:
    probs = np.load(d / "eval_official_test" / "predictions_probs.npz")
    pred = probs["probs"].argmax(1); lab = probs["labels"]
    acc_full = float((pred == lab).mean())
    acc_dedup = float((pred[keep] == lab[keep]).mean())
    stored = json.load(open(d / "eval_official_test" / "metrics.json"))
    out["brisc_supplementary"][d.name] = {
        "acc_full_recomputed": acc_full, "acc_full_stored": stored.get("accuracy"),
        "acc_diff": abs(acc_full - stored.get("accuracy", acc_full)),
        "acc_dedup_598": acc_dedup, "macro_f1_stored": stored.get("macro_f1"),
        "ece_15_stored": stored.get("ece_15"),
        "seg_dice_stored": (stored.get("segmentation") or {}).get("dice_tumor_mean"),
    }
print("brisc supplementary done, max acc diff:", max(v["acc_diff"] for v in out["brisc_supplementary"].values()))

# --- Baselines 3-seed means (s42 from MAIN, s43/s44 from EXTRA) ---
for base in ["resnet50", "efficientnet_v2_s", "convnext_tiny", "swin_t"]:
    accs = []
    for s in (42, 43, 44):
        p = MAIN / f"brisc_baseline_cls-{base}_s{s}" / "eval_official_test" / "metrics.json"
        if not p.exists():
            p = EXTRA / f"brisc_baseline_cls-{base}_s{s}" / "eval_official_test" / "metrics.json"
        accs.append(json.load(open(p))["accuracy"])
        pr = np.load(p.parent / "predictions_probs.npz") if (p.parent / "predictions_probs.npz").exists() else None
        if pr is not None:
            ded = float((pr["probs"].argmax(1)[keep] == pr["labels"][keep]).mean())
        else:
            ded = None
        out["baselines_3seed"].setdefault(base, {"acc_per_seed": accs, "acc_dedup_per_seed": []})
        out["baselines_3seed"][base]["acc_dedup_per_seed"].append(ded)
    v = out["baselines_3seed"][base]
    v["acc_mean"] = float(np.mean(accs)); v["acc_sd_sample"] = float(statistics.stdev(accs))
    dd = [x for x in v["acc_dedup_per_seed"] if x is not None]
    if len(dd) == 3:
        v["acc_dedup_mean"] = float(np.mean(dd)); v["acc_dedup_sd_sample"] = float(statistics.stdev(dd))
print("baselines:", json.dumps(out["baselines_3seed"], indent=1))

# --- Ablation case-level paired bootstrap (MDP-STD), per config, regions WT/TC/ET + mean ---
rng = np.random.default_rng(42)
arms = {"STD": [f"brats_unet3d_s{s}" for s in (42, 43, 44, 45)],
        "MDP": [f"brats_unet3d_mdp0.3_s{s}" for s in (42, 43, 44, 45)]}
abl = {r: json.load(open(FULL / r / "brats_eval_ablation.json")) for runs in arms.values() for r in runs}
configs = ["full"] + list(abl[arms["STD"][0]]["modality_ablation"].keys())
case_ids = [c["case_id"] for c in abl[arms["STD"][0]]["full"]["per_case"]]

def case_mean_dice(run, cfg, cid, region):
    d = abl[run]
    pc = d["full"]["per_case"] if cfg == "full" else d["modality_ablation"][cfg]["per_case"]
    e = next(c for c in pc if c["case_id"] == cid)
    if region == "MEAN":
        return float(np.mean([e["WT"], e["TC"], e["ET"]]))
    return float(e[region])

for cfg in configs:
    out["ablation_case_level"][cfg] = {}
    for region in ("WT", "TC", "ET", "MEAN"):
        diffs = []
        for cid in case_ids:
            s = np.mean([case_mean_dice(r, cfg, cid, region) for r in arms["STD"]])
            m = np.mean([case_mean_dice(r, cfg, cid, region) for r in arms["MDP"]])
            diffs.append(m - s)
        diffs = np.array(diffs)
        boots = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(2000)]
        out["ablation_case_level"][cfg][region] = {
            "mean_diff_mdp_minus_std": float(diffs.mean()),
            "bootstrap_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
print("ablation done")

# --- BraTS reduced runs: recompute Dice from saved masks vs stored JSON ---
REGIONS = {"WT": [1, 2, 3, 4], "TC": [1, 3, 4], "ET": [3]}
GTROOT = pathlib.Path("data/raw/BraTS2024")
for run in ("brats_red50_s42", "brats_red25_s42"):
    d = EXTRA / run
    stored = json.load(open(d / "brats_eval_fulltest.json"))["full"]["aggregate"]
    rec = {r: [] for r in REGIONS}
    for mp in sorted((d / "pred_masks_test").glob("*_pred.nii")):
        cid = mp.name.replace("_pred.nii", "")
        gt = np.asarray(nib.load(str(GTROOT / cid / f"{cid}-seg.nii")).dataobj).astype(np.int64)
        pred = np.asarray(nib.load(str(mp)).dataobj).astype(np.int64)
        for rname, labs in REGIONS.items():
            p = np.isin(pred, labs); g = np.isin(gt, labs)
            rec[rname].append(1.0 if (not p.any() and not g.any()) else 2 * np.logical_and(p, g).sum() / (p.sum() + g.sum()))
    agg = {r: float(np.mean(rec[r])) for r in REGIONS}
    out["brats_reduced"][run] = {
        "recomputed": agg, "stored": {r: stored[r]["dice_mean"] for r in REGIONS},
        "max_abs_dice_diff": float(max(abs(agg[r] - stored[r]["dice_mean"]) for r in REGIONS)),
    }
    print(run, "max dice diff", out["brats_reduced"][run]["max_abs_dice_diff"])

dest = pathlib.Path("research_documentation/evidence/brats_supplementary.json")
dest.write_text(json.dumps(out, indent=2))
print("wrote", dest)
