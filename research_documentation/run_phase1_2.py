"""Phase 1 inventory + Phase 2 metric spot-recomputation (read-only)."""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "research_documentation/evidence"
OUT.mkdir(parents=True, exist_ok=True)

# ---- Phase 1 inventory ----
inv = {"py_files_by_dir": {}, "counts": {}}
for d in ["datasets", "models", "training", "evaluation", "experiments", "losses", "metrics",
          "visualization", "tests", "configs", "manuscript", "literature", "reports",
          "verification", "research_documentation"]:
    p = ROOT / d
    if p.exists():
        inv["py_files_by_dir"][d] = {
            "py": len(list(p.rglob("*.py"))), "md": len(list(p.rglob("*.md"))),
            "yaml": len(list(p.rglob("*.yaml"))), "pdf": len(list(p.rglob("*.pdf"))),
            "docx": len(list(p.rglob("*.docx")))}
inv["root_py_total"] = len(list(ROOT.rglob("*.py")))
inv["checkpoints_best_pt"] = len(list((ROOT / "outputs/runs").glob("*/best.pt")))
inv["run_dirs"] = len([d for d in (ROOT / "outputs/runs").iterdir() if d.is_dir()])
inv["tracked_files_git"] = len(json.loads((ROOT / ".gitignore").read_text(encoding="utf-8", errors="ignore").peek(0) if False else "[]")) if False else None
import subprocess
inv["tracked_files_git"] = len(subprocess.run(["git", "ls-files"], capture_output=True, text=True, cwd=ROOT).stdout.splitlines())
inv["head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
inv["branch"] = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
for name, rel in [("brisc_manifest", "data/external/brisc2025/brisc2025/manifest.csv"),
                  ("brisc_cluster_split", "data/splits/brisc_cluster_split.json"),
                  ("brats_full_manifest", "data/splits/brats_split.json"),
                  ("brats_subset_manifest", "data/splits/brats_subset_manifest.json")]:
    inv["counts"][name] = (ROOT / rel).exists()
(OUT / "inventory.json").write_text(json.dumps(inv, indent=1), encoding="utf-8")
print("inventory:", json.dumps(inv["py_files_by_dir"], indent=0)[:600])

# ---- Phase 2 recomputation ----
res = {"classification_accuracy_recompute": {}}
runs = sorted(d for d in (ROOT / "outputs/runs").iterdir() if d.is_dir() and d.name.startswith("brisc_"))
for d in runs:
    base = d / "eval_official_test"
    mf = base / "metrics.json"
    probs = labels = None
    for fn in ("probs_labels.npz", "predictions.npz"):
        if (base / fn).exists():
            z = np.load(base / fn); probs, labels = z["probs"], z["labels"]; break
    if not mf.exists() or probs is None:
        res["classification_accuracy_recompute"][d.name] = "MISSING artifact"
        continue
    m = json.loads(mf.read_text())
    stored = m.get("classification", {}).get("accuracy", m.get("accuracy"))
    recomputed = float((probs.argmax(1) == labels).mean())
    res["classification_accuracy_recompute"][d.name] = {
        "stored": stored, "recomputed": recomputed,
        "diff": abs(recomputed - stored) if stored is not None else None, "n": int(len(labels))}

# Dice recompute reliability s42 from full predictions
p = ROOT / "outputs/runs/brisc_reliability_densenet121-reliability_s42/eval_official_test/predictions.npz"
if p.exists():
    z = np.load(p)
    fg = z["fg"][:, 0] > 0.5 if z["fg"].ndim == 4 else z["fg"] > 0.5
    gt = z["masks"] > 0
    if gt.ndim == 4: gt = gt[:, 0] > 0
    inter = (fg & gt).sum(axis=(1, 2)).astype(float)
    dice = np.where((fg.sum(axis=(1, 2)) + gt.sum(axis=(1, 2))) == 0, 1.0,
                    2 * inter / np.maximum(fg.sum(axis=(1, 2)) + gt.sum(axis=(1, 2)), 1))
    mf = json.loads((ROOT / "outputs/runs/brisc_reliability_densenet121-reliability_s42/eval_official_test/metrics.json").read_text())
    seg = mf.get("segmentation", mf.get("seg", {}))
    res["reliability_s42_dice"] = {"recomputed_mean": float(dice.mean()), "stored_segmentation_block": seg}

# BraTS aggregate arithmetic (per-case -> mean) for both subset arms
res["brats_aggregate_check"] = {}
for arm in ("brats_subset_unet3d_s42", "brats_subset_unet3d_mdp0.3_s42"):
    f = ROOT / f"outputs/runs/{arm}/brats_eval_test.json"
    if f.exists():
        d = json.loads(f.read_text())
        agg = d["full"]["aggregate"]
        pc = d["full"].get("per_case", [])
        chk = {}
        for reg in ("WT", "TC", "ET"):
            if pc and reg in pc[0]:
                chk[reg] = {"stored_mean": agg[reg]["dice_mean"],
                            "recomputed_mean": float(np.mean([c[reg] for c in pc]))}
        res["brats_aggregate_check"][arm] = chk

(OUT / "metric_recomputation.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
diffs = [v["diff"] for v in res["classification_accuracy_recompute"].values() if isinstance(v, dict)]
print("acc recompute runs:", len(res["classification_accuracy_recompute"]), "max diff:", max(diffs) if diffs else None)
print("dice:", res.get("reliability_s42_dice", {}).get("recomputed_mean"))
print("brats:", json.dumps(res["brats_aggregate_check"])[:400])
