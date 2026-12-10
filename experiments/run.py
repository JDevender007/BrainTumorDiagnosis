"""Config-driven experiment launcher (BRISC 2D).

Examples:
  python -m experiments.run --config configs/brisc_multitask.yaml --seed 42
  python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion concat --consistency-weight 0.5
  python -m experiments.run --config configs/brisc_baselines.yaml --backbone resnet50 --seed 42
  python -m experiments.run --config configs/brisc_multitask.yaml --smoke

Writes outputs/runs/<run_name>/ {config_used.yaml, training_history.json,
progress.json, best.pt, last.pt, metrics_val.json, run_log.txt}.
Test split is NOT evaluated here (see evaluation.evaluate) — validation only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from datasets.brisc import BriscPairedDataset, BriscSample
from models.baselines import BackboneClassifier
from training.trainer import Train2DConfig, resolve_device, seed_worker, set_seed, train_multitask_2d


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def samples_from_manifest(manifest_path: str | Path, split: str) -> list[BriscSample]:
    from datasets.brisc import CLASS_TO_INDEX
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out = []
    for e in payload["splits"][split]:
        out.append(BriscSample(
            image_path=Path(e["image_path"]),
            class_name=e["class_name"],
            class_index=int(e["class_index"]),
            mask_path=Path(e["mask_path"]) if e.get("mask_path") else None,
        ))
    return out


def run_name(cfg: dict, args) -> str:
    m = cfg["model"]
    parts = [cfg["experiment"].get("name", "exp")]
    if args.classification_only or cfg["model"].get("classification_only"):
        parts.append(f"cls-{m['backbone']}")
    else:
        parts.append(f"{m['backbone']}-{m.get('fusion','reliability')}")
    cons_w = float(args.consistency_weight) if args.consistency_weight is not None else float(cfg["loss"].get("consistency_weight", 0.0))
    if cons_w > 0:
        parts.append(f"cons{cons_w:g}")
    seg_w = float(args.seg_weight) if args.seg_weight is not None else float(cfg["loss"].get("seg_weight", 0.5))
    if seg_w != float(cfg["loss"].get("seg_weight", 0.5)):
        parts.append(f"segw{seg_w:g}")
    parts.append(f"s{args.seed}")
    return "_".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--fusion", default=None, choices=["reliability", "concat", "attention"])
    ap.add_argument("--consistency-weight", type=float, default=None)
    ap.add_argument("--seg-weight", type=float, default=None)
    ap.add_argument("--reliability-weight", type=float, default=None)
    ap.add_argument("--classification-only", action="store_true")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny 1-epoch pipeline test on subsets")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    exp, mdl, loss_cfg, data_cfg = cfg["experiment"], cfg["model"], cfg["loss"], cfg["data"]
    seed = args.seed if args.seed is not None else int(exp.get("seed", 42))
    epochs = 1 if args.smoke else (args.epochs or int(exp.get("epochs", 30)))
    if args.backbone: mdl["backbone"] = args.backbone
    if args.fusion: mdl["fusion"] = args.fusion
    if args.consistency_weight is not None: loss_cfg["consistency_weight"] = args.consistency_weight
    if args.seg_weight is not None: loss_cfg["seg_weight"] = args.seg_weight
    if args.reliability_weight is not None: loss_cfg["reliability_weight"] = args.reliability_weight
    cls_only = bool(args.classification_only or mdl.get("classification_only", False))

    name = args.out_name or run_name(cfg, args)
    if args.smoke:
        name = name + "_smoke"  # never let a smoke run's checkpoint be resumed by a real run
    out_dir = Path(cfg.get("output_dir", "outputs/runs")) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    set_seed(seed)

    manifest = data_cfg.get("split_manifest", "data/splits/brisc_cluster_split.json")
    if not Path(manifest).exists():
        raise SystemExit(f"Split manifest missing: {manifest}\nBuild it first: python -m datasets.manifest")
    train_samples = samples_from_manifest(manifest, "train")
    val_samples = samples_from_manifest(manifest, "val")
    if args.smoke:
        train_samples, val_samples = train_samples[:64], val_samples[:32]
    image_size = int(exp.get("image_size", 224))
    train_ds = BriscPairedDataset(train_samples, image_size=image_size, augment=bool(data_cfg.get("augment", True)))
    val_ds = BriscPairedDataset(val_samples, image_size=image_size, augment=False)
    g = torch.Generator(); g.manual_seed(seed)
    nw = 0 if args.smoke else int(exp.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=int(exp.get("batch_size", 32)), shuffle=True,
                              num_workers=nw, generator=g, worker_init_fn=seed_worker, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=int(exp.get("batch_size", 32)), shuffle=False,
                            num_workers=nw, worker_init_fn=seed_worker, pin_memory=(device.type == "cuda"))

    if cls_only:
        model = BackboneClassifier(backbone=mdl["backbone"], pretrained=bool(mdl.get("pretrained", True)),
                                   num_classes=int(mdl.get("num_classes", 4)), dropout=float(mdl.get("dropout", 0.3)))
    else:
        from losses.losses import MultiTaskLoss2D  # noqa (model build below)
        from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
        model = ReliabilityGatedMultiTaskNet(MultiTaskConfig(
            backbone=mdl["backbone"], pretrained=bool(mdl.get("pretrained", True)),
            num_classes=int(mdl.get("num_classes", 4)), dropout=float(mdl.get("dropout", 0.3)),
            fusion_dim=int(mdl.get("fusion_dim", 256)), fusion=mdl.get("fusion", "reliability"),
            seg_decoder=mdl.get("seg_decoder", "unet"),
            gate_use_disagreement=bool(mdl.get("gate_use_disagreement", True)),
            gate_use_quality=bool(mdl.get("gate_use_quality", True)),
            stop_grad_mask=bool(mdl.get("stop_grad_mask", True)),
        ))
    from losses.losses import MultiTaskLoss2D
    # class weights from train distribution (weighted_ce only)
    class_weights = None
    if loss_cfg.get("cls") == "weighted_ce":
        counts = torch.zeros(int(mdl.get("num_classes", 4)))
        for s in train_samples:
            counts[s.class_index] += 1
        class_weights = (counts.sum() / (len(counts) * counts.clamp_min(1))).float()
    loss_fn = MultiTaskLoss2D(
        cls_kind=loss_cfg.get("cls", "cross_entropy"), seg_mode=loss_cfg.get("seg", "dice_bce"),
        cls_weight=float(loss_cfg.get("cls_weight", 1.0)),
        seg_weight=0.0 if cls_only else float(loss_cfg.get("seg_weight", 0.5)),
        consistency_weight=0.0 if cls_only else float(loss_cfg.get("consistency_weight", 0.0)),
        reliability_weight=0.0 if cls_only else float(loss_cfg.get("reliability_weight", 0.0)),
        label_smoothing=float(loss_cfg.get("label_smoothing", 0.0)),
        weighting=loss_cfg.get("weighting", "fixed"), class_weights=class_weights,
    )

    # persist used config before training (provenance)
    used = {"config_file": args.config, "run_name": name, "seed": seed, "epochs": epochs,
            "classification_only": cls_only, "device": str(device),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": _git_head(), "split_manifest": str(manifest),
            "n_train": len(train_samples), "n_val": len(val_samples),
            "parameters": sum(p.numel() for p in model.parameters())}
    (out_dir / "config_used.yaml").parent.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump({**cfg, "_run": used}, f, sort_keys=False)
    (out_dir / "run_info.json").write_text(json.dumps(used, indent=2), encoding="utf-8")
    print(f"run={name} device={device} train={len(train_samples)} val={len(val_samples)} "
          f"params={used['parameters']/1e6:.2f}M epochs={epochs}", flush=True)

    t0 = time.time()
    tcfg = Train2DConfig(epochs=epochs, batch_size=int(exp.get("batch_size", 32)), lr=float(exp.get("learning_rate", 3e-4)),
                         weight_decay=float(exp.get("weight_decay", 1e-4)), patience=int(exp.get("patience", 7)),
                         grad_clip=float(exp.get("grad_clip", 1.0)), grad_accumulation=int(exp.get("grad_accumulation", 1)),
                         amp=bool(exp.get("amp", True)), seed=seed, output_dir=str(out_dir))
    result = train_multitask_2d(model, train_loader, val_loader, loss_fn, tcfg, device)
    result["runtime_s"] = round(time.time() - t0, 1)
    result["run_name"] = name
    (out_dir / "training_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str)[:1200], flush=True)
    return 0


def _git_head() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
