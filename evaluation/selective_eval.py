"""Post-training selective-prediction + robustness evaluation per arm.

For each arm (group of seed checkpoints):
- MC-dropout (T=20) on validation: entropy/MI error-detection AUROC + risk-coverage
- deep ensemble (mean probs over seeds) on validation + official test
- temperature scaling fit on validation logits, applied to official test
- corruption robustness sweep on validation (MRRS) for the seed-42 checkpoint
Writes outputs/selective/<group>.json

Usage:
  python -m evaluation.selective_eval --runs outputs/runs
Group = run dir name without trailing _s<seed>. Config read from each run's config_used.yaml.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from datasets.brisc import BriscPairedDataset, load_brisc_official_test
from evaluation.evaluate import load_model_from_config, predict_dataset
from evaluation.robustness import robustness_sweep
from experiments.run import samples_from_manifest
from training.trainer import resolve_device


def group_of(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def seed_of(name: str):
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else 999


@torch.no_grad()
def collect_logits(model, dataset, device, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits, labels, batches = [], [], []
    for b in loader:
        out = model(b[0].to(device))
        logits.append(out["logits"].float().cpu().numpy())
        labels.append(b[1].numpy())
        batches.append(b[0])
    return np.concatenate(logits), np.concatenate(labels), batches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/selective")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mc-passes", type=int, default=20)
    ap.add_argument("--groups", nargs="*", default=None, help="restrict to these group substrings")
    args = ap.parse_args()

    device = resolve_device(args.device)
    runs_dir = Path(args.runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Path]] = {}
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and (d / "best.pt").exists() and (d / "config_used.yaml").exists() and "_smoke" not in d.name and d.name != "probe_timing":
            g = group_of(d.name)
            if args.groups and not any(s in g for s in args.groups):
                continue
            groups.setdefault(g, []).append(d)

    for gname, run_dirs in sorted(groups.items()):
        run_dirs = sorted(run_dirs, key=lambda p: seed_of(p.name))
        print(f"=== {gname}: {[d.name for d in run_dirs]}", flush=True)
        with open(run_dirs[0] / "config_used.yaml") as f:
            cfg = yaml.safe_load(f)
        data_cfg = cfg["data"]
        manifest = data_cfg.get("split_manifest", "data/splits/brisc_cluster_split.json")
        image_size = int(cfg["experiment"].get("image_size", 224))
        val_ds = BriscPairedDataset(samples_from_manifest(manifest, "val"), image_size=image_size, augment=False)
        test_ds = BriscPairedDataset(load_brisc_official_test(data_cfg["brisc_root"]), image_size=image_size, augment=False)

        result = {"group": gname, "runs": [d.name for d in run_dirs]}

        # ---- per-seed deterministic + ensemble + MC (first seed) ----
        val_probs_list, test_probs_list = [], []
        val_logits_list, val_labels_ref = [], None
        mc_stats = None
        for rd in run_dirs:
            model = load_model_from_config(cfg, str(rd / "best.pt"), device)
            vp, vl, _, _, _ = predict_dataset(model, val_ds, device)
            tp, tl, _, _, _ = predict_dataset(model, test_ds, device)
            val_probs_list.append(vp); test_probs_list.append(tp)
            vlog, vlab, vbatches = collect_logits(model, val_ds, device)
            val_logits_list.append(vlog); val_labels_ref = vlab
            if seed_of(rd.name) == 42 or mc_stats is None:
                # MC-dropout on val (multitask models only; baselines use dropout layers too)
                try:
                    from evaluation.uncertainty import mc_predict
                    mc = mc_predict(model, vbatches, device, passes=args.mc_passes)
                    correct = (mc["mean_probs"].argmax(1) == vlab).astype(int)
                    err = 1 - correct
                    mc_stats = {
                        "mc_accuracy": float(correct.mean()),
                        "entropy_error_auroc": float(roc_auc_score(err, mc["predictive_entropy"])) if err.sum() and err.sum() < len(err) else None,
                        "mi_error_auroc": float(roc_auc_score(err, mc["mutual_information"])) if err.sum() and err.sum() < len(err) else None,
                        "mean_entropy": float(mc["predictive_entropy"].mean()),
                        "mean_mi": float(mc["mutual_information"].mean()),
                        "passes": args.mc_passes,
                    }
                    from metrics.metrics import risk_coverage
                    mc_stats["risk_coverage_entropy"] = risk_coverage(-mc["predictive_entropy"], correct.astype(bool))
                except Exception as e:
                    mc_stats = {"error": str(e)}
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if mc_stats:
            result["mc_dropout_seed42_val"] = mc_stats

        # ensemble
        from metrics.metrics import classification_report
        ens_val = np.mean(np.stack(val_probs_list), axis=0)
        ens_test = np.mean(np.stack(test_probs_list), axis=0)
        result["ensemble_val"] = {k: classification_report(val_labels_ref, ens_val)[k]
                                  for k in ("accuracy", "macro_f1", "ece_15", "brier")}
        # temperature: fit on val (mean-logit approx: use first seed logits? use ensemble probs -> logits via log)
        from evaluation.uncertainty import fit_temperature
        # fit T on ensemble val probs converted to pseudo-logits
        pseudo = np.log(np.clip(ens_val, 1e-9, 1))
        T = fit_temperature(pseudo, val_labels_ref, device="cpu")
        result["temperature_from_val"] = T
        # apply T to test ensemble probs
        test_labels = test_ds.samples
        y_test = np.array([s.class_index for s in test_labels])
        z = np.log(np.clip(ens_test, 1e-9, 1)) / max(T, 1e-6)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z); p_temp = e / e.sum(1, keepdims=True)
        result["ensemble_test"] = {k: classification_report(y_test, ens_test)[k]
                                   for k in ("accuracy", "macro_f1", "ece_15", "brier")}
        result["ensemble_test_temperature_scaled"] = {k: classification_report(y_test, p_temp)[k]
                                                      for k in ("accuracy", "macro_f1", "ece_15", "brier")}
        from metrics.metrics import selective_metrics
        result["ensemble_test_selective"] = selective_metrics(ens_test, y_test)["risk_coverage_confidence"]
        result["ensemble_test_scaled_selective"] = selective_metrics(p_temp, y_test)["risk_coverage_confidence"]

        # ---- robustness sweep (seed 42 ckpt, val split) ----
        rd42 = next((d for d in run_dirs if seed_of(d.name) == 42), run_dirs[0])
        model = load_model_from_config(cfg, str(rd42 / "best.pt"), device)
        loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
        batches, labs = [], []
        for b in loader:
            batches.append(b[0]); labs.append(b[1].numpy())
        labs = np.concatenate(labs)
        result["robustness_seed42_val"] = robustness_sweep(model, batches, labs, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        (out_dir / f"{gname}.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
        print(f"  MRRS={result['robustness_seed42_val']['mrrs']:.4f} cleanValAcc={result['robustness_seed42_val']['clean_accuracy']:.4f} T={T:.3f}", flush=True)
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
