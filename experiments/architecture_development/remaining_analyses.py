"""Remaining $0 analyses: (a) dedup-threshold sensitivity for all 19 BRISC runs;
(b) temperature-scaled vs raw entropy selective AURC under corruption (reliability s42).
Stored predictions only; no training, no fitting on test (T from corruption_calibration.json,
fitted on validation during the original study)."""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
cache = np.load(ROOT / "verification/novelty_collision_audit/hashes_cache.npz")
tr_ph, te_ph = cache["tr_ph"], cache["te_ph"]
meta = json.loads((ROOT / "verification/novelty_collision_audit/hashes_cache.json").read_text())
train_files = [pathlib.Path(p) for p in meta["train"]]
man = json.loads((ROOT / "data/splits/brisc_cluster_split.json").read_text())
ctr_names = {pathlib.Path(x["image_path"]).name for x in man["splits"]["train"]}
ctr_idx = np.array([i for i, p in enumerate(train_files) if p.name in ctr_names])

def popcnt(x):
    return np.array([bin(int(v)).count("1") for v in x.ravel()], dtype=np.uint8).reshape(x.shape)

dmin = np.full(len(te_ph), 99, dtype=int)
P = tr_ph[ctr_idx]
for i in range(0, len(te_ph), 200):
    dmin[i:i+200] = popcnt(te_ph[i:i+200, None] ^ P[None, :]).min(axis=1)

out = {"threshold_sensitivity_all_runs_clusterpool": {}}
for run_dir in sorted((ROOT / "outputs/runs").glob("brisc_*")):
    base = run_dir / "eval_official_test"
    probs = labels = None
    for fn in ("probs_labels.npz", "predictions.npz"):
        p = base / fn
        if p.exists():
            d = np.load(p); probs, labels = d["probs"], d["labels"]; break
    if probs is None:
        out["threshold_sensitivity_all_runs_clusterpool"][run_dir.name] = "no probs artifact"
        continue
    pred = probs.argmax(1)
    entry = {"full_acc": float((pred == labels).mean())}
    for tau in (0, 4, 6, 8):
        keep = dmin > tau
        entry[f"tau{tau}"] = {"n": int(keep.sum()), "acc": float((pred[keep] == labels[keep]).mean())}
    out["threshold_sensitivity_all_runs_clusterpool"][run_dir.name] = entry
    print(run_dir.name, round(entry["full_acc"], 4), entry["tau6"])

# (b) temperature-scaled entropy AURC
def aurc(probs, labels):
    conf_ent = -(probs * np.log(probs + 1e-12)).sum(1)
    correct = probs.argmax(1) == labels
    order = np.argsort(conf_ent)  # abstain highest entropy: retained = lowest first
    sorted_correct = correct[order]
    covs = np.linspace(0.01, 1.0, 100)
    risks = [1.0 - sorted_correct[:max(1, int(round(c * len(labels))))].mean() for c in covs]
    return float(np.trapezoid(risks, covs))

cc = json.loads((ROOT / "outputs/research_selective/corruption_calibration.json").read_text())
T = float(cc["reliability"]["s42"]["temperature"])
sig = ROOT / "outputs/research_selective/reliability_s42"
res = {"temperature_reliability_s42": T}
for split in ("val", "official_test"):
    for cond in ("clean", "gaussian_noise", "gaussian_blur", "contrast"):
        f = sig / f"{split}__{cond}.npz"
        if not f.exists(): continue
        d = np.load(f); probs, labels = d["probs"], d["labels"]
        z = np.log(np.clip(probs, 1e-12, 1)) / T
        pt = np.exp(z - z.max(1, keepdims=True)); pt /= pt.sum(1, keepdims=True)
        res[f"{split}_{cond}"] = {"aurc_raw_entropy": aurc(probs, labels), "aurc_temp_entropy": aurc(pt, labels),
                                  "acc": float((probs.argmax(1) == labels).mean())}
        print(split, cond, res[f"{split}_{cond}"])
out["temperature_scaled_selective"] = res
dest = ROOT / "outputs/architecture_development/remaining_analyses.json"
dest.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
print("saved", dest)
