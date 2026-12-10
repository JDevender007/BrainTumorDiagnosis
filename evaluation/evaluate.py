"""Checkpoint evaluation CLI.

Examples:
  python -m evaluation.evaluate --checkpoint outputs/runs/<run>/best.pt \
      --config outputs/runs/<run>/config_used.yaml --split val
  python -m evaluation.evaluate --checkpoints a/best.pt b/best.pt \
      --config configs/brisc_multitask.yaml --split official_test --ensemble
  python -m evaluation.evaluate --checkpoint ... --split official_test --robustness
Splits: val | test_local | official_test (BRISC) ; brats (full-volume, BraTS model)
Outputs metrics.json (+ predictions.npz) next to the checkpoint run dir,
or --out DIR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets.brisc import BriscPairedDataset, load_brisc_official_test
from evaluation.robustness import robustness_sweep
from evaluation.uncertainty import ensemble_probs, fit_temperature, apply_temperature
from experiments.run import samples_from_manifest
from metrics.metrics import classification_report, segmentation_2d_metrics, selective_metrics
from training.trainer import resolve_device, seed_worker


def load_model_from_config(cfg: dict, checkpoint: str, device):
    mdl = cfg["model"]
    used = cfg.get("_run", {})
    if used.get("classification_only") or mdl.get("classification_only"):
        from models.baselines import BackboneClassifier
        model = BackboneClassifier(mdl["backbone"], bool(mdl.get("pretrained", True)), int(mdl.get("num_classes", 4)), float(mdl.get("dropout", 0.3)))
    else:
        from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
        model = ReliabilityGatedMultiTaskNet(MultiTaskConfig(
            backbone=mdl["backbone"], pretrained=False,
            num_classes=int(mdl.get("num_classes", 4)), dropout=float(mdl.get("dropout", 0.3)),
            fusion_dim=int(mdl.get("fusion_dim", 256)), fusion=mdl.get("fusion", "reliability"),
            seg_decoder=mdl.get("seg_decoder", "unet"),
            gate_use_disagreement=bool(mdl.get("gate_use_disagreement", True)),
            gate_use_quality=bool(mdl.get("gate_use_quality", True)),
            stop_grad_mask=bool(mdl.get("stop_grad_mask", True)),
        ))
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_dataset(model, dataset, device, batch_size: int = 32):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_probs, all_labels, all_masks, all_fg = [], [], [], []
    gates = []
    for batch in loader:
        images = batch[0].to(device)
        out = model(images)
        p = out.get("probabilities")
        if p is None:
            p = torch.softmax(out["logits"].float(), dim=1)
        all_probs.append(p.float().cpu().numpy())
        all_labels.append(batch[1].numpy())
        if len(batch) > 2:
            all_masks.append(batch[2].numpy())
        if out.get("fg_prob") is not None:
            all_fg.append(out["fg_prob"].float()[:, 0].cpu().numpy())
        if out.get("gate") is not None:
            gates.append(out["gate"].float().cpu().numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    masks = np.concatenate(all_masks) if all_masks else None
    fg = np.concatenate(all_fg) if all_fg else None
    gate = np.concatenate(gates) if gates else None
    return probs, labels, masks, fg, gate


def evaluate_probs(probs, labels, masks=None, fg=None, gate=None, with_selective=True) -> dict:
    report = classification_report(labels, probs)
    if masks is not None and fg is not None:
        report["segmentation"] = segmentation_2d_metrics(fg > 0.5, masks > 0)
    if gate is not None:
        g = np.asarray(gate).reshape(-1)
        report["gate"] = {"mean": float(g.mean()), "std": float(g.std()),
                          "min": float(g.min()), "max": float(g.max())}
    if with_selective:
        report["selective"] = selective_metrics(probs, labels)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoints", nargs="+", default=None, help="for --ensemble")
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test_local", "official_test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--temperature-from-val", action="store_true",
                    help="fit temperature on val split of same manifest, apply to requested split")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = resolve_device(args.device)
    data_cfg = cfg["data"]
    manifest = data_cfg.get("split_manifest", "data/splits/brisc_cluster_split.json")
    image_size = int(cfg["experiment"].get("image_size", 224))
    if args.split == "official_test":
        samples = load_brisc_official_test(data_cfg["brisc_root"])
    else:
        samples = samples_from_manifest(manifest, args.split)
    dataset = BriscPairedDataset(samples, image_size=image_size, augment=False)

    ckpts = args.checkpoints or ([args.checkpoint] if args.checkpoint else [])
    if not ckpts:
        raise SystemExit("provide --checkpoint or --checkpoints")
    temperature = None
    if args.temperature_from_val:
        val_samples = samples_from_manifest(manifest, "val")
        val_ds = BriscPairedDataset(val_samples, image_size=image_size, augment=False)
        m0 = load_model_from_config(cfg, ckpts[0], device)
        # collect val logits
        logits_all, labels_all = [], []
        m0.eval()
        with torch.no_grad():
            for i in range(0, len(val_ds), 64):
                xs = torch.stack([val_ds[j][0] for j in range(i, min(i + 64, len(val_ds)))])
                out = m0(xs.to(device))
                logits_all.append(out["logits"].float().cpu().numpy())
                labels_all.append(np.array([val_ds[j][1].item() for j in range(i, min(i + 64, len(val_ds)))]))
        temperature = fit_temperature(np.concatenate(logits_all), np.concatenate(labels_all), device=str(device))
        print(f"fitted temperature (val): {temperature:.4f}", flush=True)

    if args.ensemble and len(ckpts) > 1:
        all_probs = []
        masks = fg_all = None
        labels = None
        fgs = []
        for ck in ckpts:
            m = load_model_from_config(cfg, ck, device)
            probs, labels, masks, fg, gate = predict_dataset(m, dataset, device)
            if temperature:
                # temperature applies to logits; approximate via prob^(1/T) renorm
                probs = probs ** (1.0 / temperature)
                probs = probs / probs.sum(1, keepdims=True)
            all_probs.append(probs)
            if fg is not None:
                fgs.append(fg)
        probs = ensemble_probs(all_probs)
        fg = np.mean(np.stack(fgs), axis=0) if fgs else None
        report = evaluate_probs(probs, labels, masks, fg)
        report["ensemble_of"] = ckpts
    else:
        model = load_model_from_config(cfg, ckpts[0], device)
        probs, labels, masks, fg, gate = predict_dataset(model, dataset, device)
        if temperature:
            probs = probs ** (1.0 / temperature)
            probs = probs / probs.sum(1, keepdims=True)
        report = evaluate_probs(probs, labels, masks, fg, gate)

    if args.robustness:
        from evaluation.robustness import predict_probs as _pp  # noqa
        # collect normalized image batches
        batches, labs = [], []
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        for b in loader:
            batches.append(b[0]); labs.append(b[1].numpy())
        labs = np.concatenate(labs)
        if not args.ensemble:
            report["robustness"] = robustness_sweep(model, batches, labs, device)
    report["temperature"] = temperature
    report["split"] = args.split
    report["n"] = int(len(labels))

    out_dir = Path(args.out) if args.out else (Path(ckpts[0]).parent / f"eval_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    np.savez_compressed(out_dir / "predictions.npz", probs=probs, labels=labels,
                        masks=masks if masks is not None else np.array([]),
                        fg=fg if fg is not None else np.array([]))
    print(json.dumps({k: report[k] for k in ("accuracy", "macro_f1", "ece_15", "brier", "n") if k in report}, indent=2))
    print(f"wrote {out_dir}/metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
