"""BraTS 3D U-Net training launcher.

  python -m experiments.run_brats --config configs/brats_seg.yaml --seed 42
  python -m experiments.run_brats --config configs/brats_seg.yaml --seed 42 --modality-dropout-p 0.3 --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from datasets.brats import BraTSPatchDataset, cases_from_manifest
from models.unet3d import UNet3D
from training.trainer import Train3DConfig, resolve_device, seed_worker, set_seed, train_brats_3d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--modality-dropout-p", type=float, default=None)
    ap.add_argument("--patch-size", type=int, default=None)
    ap.add_argument("--max-train-cases", type=int, default=None, help="evenly-spaced subset (for bounded local runs)")
    ap.add_argument("--max-val-cases", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    exp, mdl, data_cfg = cfg["experiment"], cfg["model"], cfg["data"]
    seed = args.seed if args.seed is not None else int(exp.get("seed", 42))
    mdp = float(mdl.get("modality_dropout_p", 0.0)) if args.modality_dropout_p is None else args.modality_dropout_p
    name = f"{exp.get('name','brats')}_mdp{mdp:g}_s{seed}" if mdp > 0 else f"{exp.get('name','brats')}_s{seed}"
    out_dir = Path(cfg.get("output_dir", "outputs/runs")) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    set_seed(seed)
    manifest = json.loads(Path(data_cfg["split_manifest"]).read_text(encoding="utf-8"))
    def _subset(cases, n):
        if n is None or n >= len(cases):
            return cases
        idx = [round(i * (len(cases) - 1) / max(n - 1, 1)) for i in range(n)]
        return [cases[i] for i in sorted(set(idx))]

    train_cases = _subset(cases_from_manifest(manifest, "train"), args.max_train_cases)
    val_cases = _subset(cases_from_manifest(manifest, "validation"), args.max_val_cases)
    if args.smoke:
        train_cases, val_cases = train_cases[:4], val_cases[:2]
    patch = (args.patch_size,) * 3 if args.patch_size else tuple(data_cfg.get("patch_size", [96, 96, 96]))
    train_ds = BraTSPatchDataset(train_cases, patch_size=patch, samples_per_case=int(data_cfg.get("samples_per_case", 6)),
                                 foreground_ratio=float(data_cfg.get("foreground_ratio", 0.7)),
                                 modality_dropout_p=mdp, seed=seed)
    val_ds = BraTSPatchDataset(val_cases, patch_size=patch, samples_per_case=2,
                               foreground_ratio=0.7, modality_dropout_p=0.0, seed=seed + 1)
    nw = 0 if args.smoke else int(exp.get("num_workers", 4))
    g = torch.Generator(); g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=int(exp.get("batch_size", 2)), shuffle=True, num_workers=nw,
                              generator=g, worker_init_fn=seed_worker, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=int(exp.get("batch_size", 2)), shuffle=False, num_workers=nw,
                            worker_init_fn=seed_worker, pin_memory=(device.type == "cuda"))
    model = UNet3D(in_channels=int(mdl.get("in_channels", 4)), num_classes=int(mdl.get("num_classes", 5)),
                   base_channels=int(mdl.get("base_channels", 16)), dropout=float(mdl.get("dropout", 0.1)))
    info = {"run_name": name, "seed": seed, "modality_dropout_p": mdp, "device": str(device),
            "n_train_cases": len(train_cases), "n_val_cases": len(val_cases),
            "parameters": sum(p.numel() for p in model.parameters())}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info, flush=True)
    tcfg = Train3DConfig(epochs=1 if args.smoke else (args.epochs or int(exp.get("epochs", 60))),
                         lr=float(exp.get("learning_rate", 3e-4)), weight_decay=float(exp.get("weight_decay", 1e-5)),
                         patience=int(exp.get("patience", 12)), grad_accumulation=int(exp.get("grad_accumulation", 2)),
                         amp=bool(exp.get("amp", True)), seed=seed, output_dir=str(out_dir))
    result = train_brats_3d(model, train_loader, val_loader, tcfg, device)
    (out_dir / "training_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
