"""Full-volume BraTS evaluation with sliding-window inference + modality ablation.

  python -m evaluation.brats_eval --checkpoint outputs/runs/<run>/best.pt \
      --manifest data/splits/brats_split.json --split test --modality-ablation
Reports per-case WT/TC/ET Dice + HD95 (mm), aggregated mean/std/median.
Modality ablation: re-run inference with each modality zeroed (missing-modality robustness, E07).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from datasets.brats import MODALITIES, _load_volume, cases_from_manifest, normalize_modality
from metrics.metrics import hd95, region_dice_3d
from models.unet3d import UNet3D
from training.trainer import resolve_device

REGIONS = {"WT": [1, 2, 3, 4], "TC": [1, 3, 4], "ET": [3]}


@torch.no_grad()
def sliding_window_predict(model, vol: np.ndarray, device, patch=(96, 96, 96), overlap=0.5) -> np.ndarray:
    """vol [4,D,H,W] normalized -> label map [D,H,W] (numpy int)."""
    model.eval()
    C, D, H, W = vol.shape
    pd, ph, pw = patch
    stride = (max(1, int(pd * (1 - overlap))), max(1, int(ph * (1 - overlap))), max(1, int(pw * (1 - overlap))))
    def starts(size, p, s):
        if size <= p:
            return [0]
        pts = list(range(0, size - p + 1, s))
        if pts[-1] != size - p:
            pts.append(size - p)
        return pts
    prob_sum = np.zeros((5, D, H, W), dtype=np.float32)
    wsum = np.zeros((1, D, H, W), dtype=np.float32)
    # gaussian-ish weight: uniform window weighted by distance to edge (simple ramp)
    def ramp(p):
        x = np.linspace(0, 1, p)
        return np.minimum(x, 1 - x) * 2 + 0.1
    wgt = (ramp(pd)[:, None, None] * ramp(ph)[None, :, None] * ramp(pw)[None, None, :]).astype(np.float32)
    for z0 in starts(D, pd, stride[0]):
        for y0 in starts(H, ph, stride[1]):
            for x0 in starts(W, pw, stride[2]):
                patch = vol[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
                pad = []
                for dim, p in enumerate(patch.shape[1:], start=1):
                    pad.append((0, max(0, p - [pd, ph, pw][dim - 1])))
                # pad patch to full patch size if volume smaller (unlikely for BraTS)
                pp = np.pad(patch, [(0, 0), (0, pd - patch.shape[1]), (0, ph - patch.shape[2]), (0, pw - patch.shape[3])]) if patch.shape[1:] != patch.shape[1:] else patch
                pp = np.pad(patch, [(0, 0), (0, pd - patch.shape[1]), (0, ph - patch.shape[2]), (0, pw - patch.shape[3])])
                t = torch.from_numpy(pp[None].astype(np.float32)).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(t)
                prob = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
                prob = prob[:, :pd, :ph, :pw]
                prob_sum[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw] += prob * wgt[None]
                wsum[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw] += wgt[None]
    avg = prob_sum / np.maximum(wsum, 1e-6)
    return avg.argmax(0).astype(np.int64)


def load_case_volume(case, zero_modalities: tuple[str, ...] = ()) -> np.ndarray:
    vols = []
    for m in MODALITIES:
        v = normalize_modality(_load_volume(case.modality_path(m)))
        if m in zero_modalities:
            v = np.zeros_like(v)
        vols.append(v)
    return np.stack(vols, axis=0)


def evaluate_cases(model, cases, device, zero_modalities: tuple[str, ...] = (), patch=(96, 96, 96), save_masks_dir=None) -> dict:
    per_case = []
    for case in cases:
        vol = load_case_volume(case, zero_modalities)
        gt = _load_volume(case.seg_path).astype(np.int64)
        pred = sliding_window_predict(model, vol, device, patch=patch)
        if save_masks_dir is not None:
            import nibabel as nib
            from pathlib import Path as _P
            _P(save_masks_dir).mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(pred.astype(np.int32), affine=np.eye(4)), str(_P(save_masks_dir) / f"{case.case_id}_pred.nii"))
        rd = region_dice_3d(pred, gt)
        entry = {"case_id": case.case_id, "patient_id": case.patient_id, **{k: rd[k] for k in ("WT", "TC", "ET")}}
        for region, labs in REGIONS.items():
            entry[f"hd95_{region}"] = hd95(np.isin(pred, labs), np.isin(gt, labs))
        per_case.append(entry)
    agg = {}
    for region in ("WT", "TC", "ET"):
        vals = np.array([e[region] for e in per_case], dtype=float)
        hds = np.array([e[f"hd95_{region}"] for e in per_case], dtype=float)
        agg[region] = {"dice_mean": float(np.nanmean(vals)), "dice_std": float(np.nanstd(vals)),
                       "dice_median": float(np.nanmedian(vals)),
                       "hd95_mean": float(np.nanmean(hds))}
    agg["mean_wt_tc_et_dice"] = float(np.mean([agg[r]["dice_mean"] for r in ("WT", "TC", "ET")]))
    return {"aggregate": agg, "per_case": per_case, "n_cases": len(per_case),
            "zero_modalities": list(zero_modalities)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="data/splits/brats_split.json")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--base-channels", type=int, default=16)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--modality-ablation", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-masks-dir", default=None, help="if set, save full-modality prediction masks (NIfTI) here")
    ap.add_argument("--full-only", action="store_true", help="only full-modality evaluation (no ablation configs)")
    args = ap.parse_args()
    device = resolve_device(args.device)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases = cases_from_manifest(manifest, args.split)
    model = UNet3D(4, 5, base_channels=args.base_channels, dropout=0.1).to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    model.eval()
    patch = (args.patch,) * 3
    result = {"split": args.split, "checkpoint": args.checkpoint,
              "full": evaluate_cases(model, cases, device, (), patch, save_masks_dir=args.save_masks_dir)}
    if args.modality_ablation and not args.full_only:
        result["modality_ablation"] = {}
        for m in MODALITIES:
            print(f"ablating {m}...", flush=True)
            result["modality_ablation"][m] = evaluate_cases(model, cases, device, (m,), patch)
        # all-but-one and pairs of clinical interest
        for name, zeros in [("only_t1c", ("t1n", "t2w", "t2f")), ("no_t1c", ("t1c",)), ("only_t2f", ("t1n", "t1c", "t2w"))]:
            print(f"ablating {name}...", flush=True)
            result["modality_ablation"][name] = evaluate_cases(model, cases, device, zeros, patch)
    out = Path(args.out) if args.out else Path(args.checkpoint).parent / f"brats_eval_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(json.dumps(result["full"]["aggregate"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
