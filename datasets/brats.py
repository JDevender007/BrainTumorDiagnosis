"""BraTS 2024 3D dataset (separate pipeline from 2D BRISC).

Local data: data/raw/BraTS2024/<case>/*.nii with modalities t1n,t1c,t2w,t2f,seg.
Split is PATIENT-level (case prefix before last '-'), seed 42, 70/15/15.
Labels (BraTS 2024 schema): 0 background, 1 NETC, 2 SNFH(edema), 3 ET, 4 RC.
Regions: WT={1,2,3,4}, TC={1,3,4}, ET={3}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
LABEL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}


@dataclass(frozen=True)
class BraTSCase:
    case_id: str
    patient_id: str
    case_dir: Path

    def modality_path(self, mod: str) -> Path:
        return self.case_dir / f"{self.case_id}-{mod}.nii"

    @property
    def seg_path(self) -> Path:
        return self.case_dir / f"{self.case_id}-seg.nii"


def extract_patient_id(case_id: str) -> str:
    return case_id.rsplit("-", 1)[0]


def discover_brats_cases(root: str | Path) -> list[BraTSCase]:
    root = Path(root)
    cases = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if all((d / f"{d.name}-{m}.nii").exists() for m in MODALITIES) and (d / f"{d.name}-seg.nii").exists():
            cases.append(BraTSCase(d.name, extract_patient_id(d.name), d))
    if not cases:
        raise RuntimeError(f"No complete BraTS cases under {root}")
    return cases


def build_patient_split_manifest(root: str | Path, seed: int = 42) -> dict:
    cases = discover_brats_cases(root)
    patients = sorted({c.patient_id for c in cases})
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    split_of = {}
    for p in patients[:n_train]:
        split_of[p] = "train"
    for p in patients[n_train:n_train + n_val]:
        split_of[p] = "validation"
    for p in patients[n_train + n_val:]:
        split_of[p] = "test"
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for c in cases:
        splits[split_of[c.patient_id]].append(
            {"case_id": c.case_id, "patient_id": c.patient_id, "case_dir": c.case_dir.as_posix()})
    # integrity: no patient in two splits
    seen = {}
    for sp, entries in splits.items():
        for e in entries:
            assert seen.get(e["patient_id"], sp) == sp
            seen[e["patient_id"]] = sp
    return {
        "schema_version": 1, "dataset": "BraTS2024", "split_level": "patient",
        "seed": seed, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "statistics": {
            "total_cases": len(cases), "total_patients": len(patients),
            "cases_per_split": {k: len(v) for k, v in splits.items()},
            "patients_per_split": {k: len({e["patient_id"] for e in v}) for k, v in splits.items()},
        },
        "splits": splits,
    }


def cases_from_manifest(manifest: dict, split: str) -> list[BraTSCase]:
    return [BraTSCase(e["case_id"], e["patient_id"], Path(e["case_dir"])) for e in manifest["splits"][split]]


def _load_volume(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)


def normalize_modality(vol: np.ndarray) -> np.ndarray:
    """Z-score within non-zero (brain) mask; robust to modality dropout (all-zero -> zeros)."""
    mask = vol > 0
    if mask.sum() < 10:
        return np.zeros_like(vol)
    m, s = vol[mask].mean(), vol[mask].std()
    if s < 1e-8:
        return np.zeros_like(vol)
    return ((vol - m) / s) * mask


class BraTSPatchDataset(Dataset):
    """Random / foreground-biased patch sampler. Yields (vol [4,D,H,W], seg [D,H,W] long).

    modality_dropout_p: with this prob, zero one modality channel (training augmentation
    for missing-modality robustness; recorded in run config).
    """

    def __init__(self, cases: Sequence[BraTSCase], patch_size=(96, 96, 96), samples_per_case: int = 6,
                 foreground_ratio: float = 0.7, modality_dropout_p: float = 0.0, seed: int = 42):
        self.cases = list(cases)
        self.patch = tuple(patch_size)
        self.samples_per_case = int(samples_per_case)
        self.foreground_ratio = foreground_ratio
        self.modality_dropout_p = modality_dropout_p
        self.seed = seed

    def __len__(self) -> int:
        return len(self.cases) * self.samples_per_case

    def __getitem__(self, idx: int):
        case = self.cases[idx // self.samples_per_case]
        rng = random.Random(self.seed * 1000003 + idx)
        vols = [normalize_modality(_load_volume(case.modality_path(m))) for m in MODALITIES]
        seg = _load_volume(case.seg_path).astype(np.int64)
        for k in list(LABEL_MAP):
            seg[seg == k] = LABEL_MAP[k]
        vol = np.stack(vols, axis=0)  # [4,D,H,W]
        D, H, W = seg.shape
        pd, ph, pw = self.patch
        if rng.random() < self.foreground_ratio:
            fg = np.argwhere(seg > 0)
            if len(fg):
                c = fg[rng.randrange(len(fg))]
                z0 = int(np.clip(c[0] - rng.randrange(pd), 0, max(D - pd, 0)))
                y0 = int(np.clip(c[1] - rng.randrange(ph), 0, max(H - ph, 0)))
                x0 = int(np.clip(c[2] - rng.randrange(pw), 0, max(W - pw, 0)))
            else:
                z0 = rng.randrange(max(D - pd, 1)); y0 = rng.randrange(max(H - ph, 1)); x0 = rng.randrange(max(W - pw, 1))
        else:
            z0 = rng.randrange(max(D - pd, 1)); y0 = rng.randrange(max(H - ph, 1)); x0 = rng.randrange(max(W - pw, 1))
        zp, yp, xp = slice(z0, z0 + pd), slice(y0, y0 + ph), slice(x0, x0 + pw)
        patch_vol, patch_seg = vol[:, zp, yp, xp], seg[zp, yp, xp]
        if self.modality_dropout_p > 0 and rng.random() < self.modality_dropout_p:
            drop = rng.randrange(4)
            patch_vol[drop] = 0.0
        return torch.from_numpy(np.ascontiguousarray(patch_vol)), torch.from_numpy(np.ascontiguousarray(patch_seg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/BraTS2024")
    ap.add_argument("--out", default="data/splits/brats_split.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--build-manifest", action="store_true")
    args = ap.parse_args()
    manifest = build_patient_split_manifest(args.root, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=1)
    out.write_text(payload, encoding="utf-8")
    print(json.dumps(manifest["statistics"], indent=1))
    print("sha256", hashlib.sha256(payload.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
