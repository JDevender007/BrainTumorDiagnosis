"""BRISC 2025 paired 2D dataset (classification + binary segmentation).

Layout expected under brisc_root:
  classification_task/{train,test}/{glioma,meningioma,pituitary,no_tumor}/*.jpg
  segmentation_task/{train,test}/images/*.jpg + masks/*.png (same basename)

Facts baked into this loader (verified on disk):
- Segmentation images are exactly the tumor-class classification images
  (4,793 of 6,000); no_tumor images have no mask file. By the definition of
  the class label a no-tumor slice has an empty tumor mask, so the loader
  yields an all-zero mask for those samples (disclosed in dataset docs).
- Masks are 512x512 uint8 anti-aliased (0..255); threshold >=128 -> binary.
- There are NO patient identifiers in BRISC filenames. Splits from
  datasets.manifest are near-duplicate-cluster grouped, never patient-level.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ("Glioma", "Meningioma", "Pituitary", "No Tumor")
CLASS_TO_INDEX = {n: i for i, n in enumerate(CLASS_NAMES)}
_FOLDER_TO_CLASS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
    "no_tumor": "No Tumor",
    "notumor": "No Tumor",
    "no tumor": "No Tumor",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BriscSample:
    image_path: Path
    class_name: str
    class_index: int
    mask_path: Optional[Path] = None  # None => no-tumor (empty mask)


def _find_mask(seg_root: Path, split: str, image_name: str) -> Optional[Path]:
    stem = Path(image_name).stem
    cand = seg_root / "segmentation_task" / split / "masks" / f"{stem}.png"
    return cand if cand.exists() else None


def discover_brisc_samples(brisc_root: str | Path, split: str = "train") -> list[BriscSample]:
    root = Path(brisc_root)
    cls_dir = root / "classification_task" / split
    if not cls_dir.is_dir():
        raise FileNotFoundError(f"BRISC classification dir missing: {cls_dir}")
    samples: list[BriscSample] = []
    for folder in sorted(cls_dir.iterdir()):
        if not folder.is_dir():
            continue
        class_name = _FOLDER_TO_CLASS.get(folder.name.lower())
        if class_name is None:
            continue
        for img in sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")) + sorted(folder.glob("*.png")):
            samples.append(BriscSample(
                image_path=img,
                class_name=class_name,
                class_index=CLASS_TO_INDEX[class_name],
                mask_path=_find_mask(root, split, img.name),
            ))
    if not samples:
        raise RuntimeError(f"No BRISC samples under {cls_dir}")
    return samples


def load_brisc_official_test(brisc_root: str | Path) -> list[BriscSample]:
    """Official BRISC test split — final evaluation only, never for tuning."""
    return discover_brisc_samples(brisc_root, split="test")


def build_transforms(image_size: int = 224, augment: bool = False):
    steps = [transforms.Resize((image_size, image_size))]
    if augment:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class BriscPairedDataset(Dataset):
    """Yields (image [3,H,W] float, label long scalar, mask [H,W] long {0,1})."""

    def __init__(self, samples: Sequence[BriscSample], image_size: int = 224, augment: bool = False):
        self.samples = list(samples)
        if not self.samples:
            raise ValueError("BriscPairedDataset received no samples")
        self.image_size = image_size
        self.augment = augment
        self.img_tf = build_transforms(image_size, augment=augment)
        self.eval_tf = build_transforms(image_size, augment=False)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        # One shared flip decision for image+mask (alignment-safe).
        flip = bool(self.augment and random.Random(1234567 + idx).random() < 0.5)
        img = Image.open(s.image_path).convert("RGB")
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if s.mask_path is not None:
            mask_img = Image.open(s.mask_path).convert("L")
            if flip:
                mask_img = mask_img.transpose(Image.FLIP_LEFT_RIGHT)
            mask_img = mask_img.resize((self.image_size, self.image_size), Image.NEAREST)
            marr = np.asarray(mask_img)
            mask = torch.from_numpy((marr >= 128).astype(np.int64))
        else:
            mask = torch.zeros((self.image_size, self.image_size), dtype=torch.int64)
        # Intensity augmentation on image only (after flip), then fixed normalize path.
        if self.augment:
            jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
            img = jitter(img)
            tf = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
            image = tf(img)
        else:
            image = self.eval_tf(img)
        label = torch.tensor(s.class_index, dtype=torch.long)
        return image, label, mask
