"""Main research experiment: per-sample reliability signals under corruption.

For each arm/seed checkpoint: run model on validation + official-test under
clean + configured corruptions, store probs/labels/signals/per-sample-Dice
to outputs/research_selective/<arm>_s<seed>/<split>__<condition>.npz.
Abstention fitting/evaluation happens downstream (selective_study.py) so
thresholds are fitted on validation only and never touch test.

Usage:
  python -m experiments.research.evaluate_proposed --arm reliability --seed 42
  python -m experiments.research.evaluate_proposed --arm concat --seed 42 --smoke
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
from datasets.corruptions import apply_corruption
from experiments.run import samples_from_manifest
from models.research.reliability_estimator import SIGNAL_NAMES, compute_signals
from training.trainer import resolve_device

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

ARM_RUNS = {
    "reliability": ("brisc_reliability_densenet121-reliability_s{seed}", "multitask", "reliability"),
    "concat": ("brisc_reliability_densenet121-concat_s{seed}", "multitask", "concat"),
    "attention": ("brisc_reliability_densenet121-attention_s{seed}", "multitask", "attention"),
    "cons": ("brisc_reliability_densenet121-reliability_cons0.5_s{seed}", "multitask", "reliability"),
    "densecls": ("brisc_baseline_cls-densenet121_s{seed}", "cls", "densenet121"),
}


def build_model(arm: str, device):
    _, kind, fusion = ARM_RUNS[arm]
    if kind == "cls":
        from models.baselines import BackboneClassifier
        return BackboneClassifier("densenet121", pretrained=False), kind
    from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
    return ReliabilityGatedMultiTaskNet(MultiTaskConfig(
        backbone="densenet121", pretrained=False, fusion=fusion, seg_decoder="unet")), kind


@torch.no_grad()
def run_condition(model, loader, device, cond_name, sev_idx, seed, mc_passes: int = 0):
    model.eval()
    probs_all, labels_all, dice_all = [], [], []
    sig_acc = {k: [] for k in SIGNAL_NAMES}
    mc_acc = {"mc_entropy": [], "mc_mi": [], "mc_probs": []}
    for bi, batch in enumerate(loader):
        x = batch[0].to(device)
        labels = batch[1].numpy()
        masks = batch[2] if len(batch) > 2 else None
        if cond_name != "clean":
            mean = IMAGENET_MEAN.to(device); std = IMAGENET_STD.to(device)
            x01 = (x * std + mean).clamp(0, 1)
            x01 = apply_corruption(cond_name, x01, sev_idx, seed=int(seed) * 100003 + bi * 131)
            x = (x01 - mean) / std
        out = model(x)
        probs = out["probabilities"] if out.get("probabilities") is not None else torch.softmax(out["logits"].float(), 1)
        probs_all.append(probs.float().cpu().numpy())
        labels_all.append(labels)
        sig = compute_signals(out)
        for k in SIGNAL_NAMES:
            sig_acc[k].append(np.asarray(sig[k].cpu(), dtype=np.float64))
        if mc_passes > 0 and hasattr(model, "predict_mc"):
            from models.research.uncertainty_module import mc_signals
            mc = mc_signals(model, batch[0], passes=mc_passes)
            mc_acc["mc_entropy"].append(mc["mc_entropy"])
            mc_acc["mc_mi"].append(mc["mc_mi"])
            mc_acc["mc_probs"].append(mc["mc_mean_probs"].astype(np.float32))
        if masks is not None and out.get("fg_prob") is not None:
            pred = (out["fg_prob"].float()[:, 0].cpu().numpy() > 0.5)
            gt = masks.numpy() > 0
            for i in range(len(gt)):
                inter = np.logical_and(pred[i], gt[i]).sum()
                denom = pred[i].sum() + gt[i].sum()
                dice_all.append(1.0 if denom == 0 else 2 * inter / denom)
    data = {"probs": np.concatenate(probs_all).astype(np.float32), "labels": np.concatenate(labels_all)}
    for k in SIGNAL_NAMES:
        data[f"sig_{k}"] = np.concatenate(sig_acc[k]) if sig_acc[k] else np.array([])
    if dice_all:
        data["dice"] = np.array(dice_all, dtype=np.float64)
    if mc_acc["mc_entropy"]:
        data["mc_entropy"] = np.concatenate(mc_acc["mc_entropy"])
        data["mc_mi"] = np.concatenate(mc_acc["mc_mi"])
        data["mc_probs"] = np.concatenate(mc_acc["mc_probs"])
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/research/proposed_model.yaml")
    ap.add_argument("--arm", required=True, choices=list(ARM_RUNS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mc-passes", type=int, default=0, help="if >0, also store MC-dropout mean probs/entropy/MI (clean condition recommended)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    sel = cfg["selective"]
    device = resolve_device(args.device)
    run_name = ARM_RUNS[args.arm][0].format(seed=args.seed)
    ckpt = Path("outputs/runs") / run_name / "best.pt"
    if not ckpt.exists():
        raise SystemExit(f"checkpoint missing: {ckpt}")
    model, kind = build_model(args.arm, device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) else ck)
    model.to(device).eval()

    manifest = "data/splits/brisc_cluster_split.json"
    splits = {}
    splits["val"] = BriscPairedDataset(samples_from_manifest(manifest, "val"), image_size=224, augment=False)
    splits["official_test"] = BriscPairedDataset(load_brisc_official_test("data/external/brisc2025/brisc2025"), image_size=224, augment=False)
    if args.smoke:
        for k in splits:
            ds = splits[k]
            ds.samples = ds.samples[:128]
    conditions = sel["conditions"]
    if args.smoke:
        conditions = [c for c in conditions if c["name"] in ("clean", "gaussian_noise")]
    out_dir = Path(sel.get("output_dir", "outputs/research_selective")) / f"{args.arm}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"arm": args.arm, "seed": args.seed, "run": run_name, "kind": kind,
            "checkpoint": str(ckpt), "conditions": conditions}
    for split_name, ds in splits.items():
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        for cond in conditions:
            sev_idx = int(cond.get("severity", 0)) - 1 if cond["name"] != "clean" else 0
            sev_idx = max(sev_idx, 0)
            data = run_condition(model, loader, device, cond["name"], sev_idx, args.seed,
                                 mc_passes=args.mc_passes if cond["name"] == "clean" else 0)
            out_path = out_dir / f"{split_name}__{cond['name']}.npz"
            np.savez_compressed(out_path, **data)
            acc = float((data["probs"].argmax(1) == data["labels"]).mean())
            print(f"{args.arm} s{args.seed} {split_name} {cond['name']}: acc={acc:.4f} -> {out_path}", flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
