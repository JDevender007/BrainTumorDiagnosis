"""ViT-B/16 classification-only baseline runner (supplementary runs, 2026-12-14).

Same BRISC cluster-grouped protocol, data pipeline, optimizer settings and
trainer as experiments/run.py classification-only baselines; only the model
differs (ViTClassifier, ImageNet-pretrained). Writes the same run artifacts
(config_used.yaml, run_info.json, training_result.json, best.pt/last.pt).
"""
from __future__ import annotations
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.brisc import BriscPairedDataset
from experiments.run import samples_from_manifest
from models.baselines import ViTClassifier
from training.trainer import Train2DConfig, resolve_device, seed_worker, set_seed, train_multitask_2d
from losses.losses import MultiTaskLoss2D


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()

    epochs = 1 if args.smoke else (args.epochs or 30)
    name = args.out_name or f"brisc_baseline_cls-vit_b16_s{args.seed}"
    if args.smoke:
        name += "_smoke"
    out_dir = Path("outputs/runs") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    set_seed(args.seed)

    manifest = "data/splits/brisc_cluster_split.json"
    train_samples = samples_from_manifest(manifest, "train")
    val_samples = samples_from_manifest(manifest, "val")
    if args.smoke:
        train_samples, val_samples = train_samples[:64], val_samples[:32]
    train_ds = BriscPairedDataset(train_samples, image_size=224, augment=True)
    val_ds = BriscPairedDataset(val_samples, image_size=224, augment=False)
    g = torch.Generator(); g.manual_seed(args.seed)
    nw = 0 if args.smoke else 4
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=nw,
                              generator=g, worker_init_fn=seed_worker, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=nw,
                            worker_init_fn=seed_worker, pin_memory=(device.type == "cuda"))

    model = ViTClassifier(num_classes=4, pretrained=True, dropout=0.3)
    loss_fn = MultiTaskLoss2D(cls_kind="cross_entropy", seg_mode="dice_bce",
                              cls_weight=1.0, seg_weight=0.0, consistency_weight=0.0,
                              reliability_weight=0.0, label_smoothing=0.0, weighting="fixed")

    used = {"config_file": "experiments/run_vit.py (protocol = configs/brisc_baselines.yaml)",
            "run_name": name, "seed": args.seed, "epochs": epochs,
            "classification_only": True, "backbone": "vit_b16", "pretrained": True,
            "device": str(device), "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split_manifest": manifest, "n_train": len(train_samples), "n_val": len(val_samples),
            "parameters": sum(p.numel() for p in model.parameters())}
    (out_dir / "run_info.json").write_text(json.dumps(used, indent=2), encoding="utf-8")
    (out_dir / "config_used.yaml").write_text(json.dumps(used, indent=1), encoding="utf-8")
    print(f"run={name} device={device} train={len(train_samples)} val={len(val_samples)} "
          f"params={used['parameters']/1e6:.2f}M epochs={epochs}", flush=True)

    t0 = time.time()
    tcfg = Train2DConfig(epochs=epochs, batch_size=32, lr=3e-4, weight_decay=1e-4, patience=7,
                         grad_clip=1.0, grad_accumulation=1, amp=True, seed=args.seed,
                         output_dir=str(out_dir))
    result = train_multitask_2d(model, train_loader, val_loader, loss_fn, tcfg, device)
    result["runtime_s"] = round(time.time() - t0, 1)
    result["run_name"] = name
    (out_dir / "training_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str)[:1200], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
