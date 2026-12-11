"""Grad-CAM explainability + faithfulness (mass-in-mask vs ground-truth tumor mask)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x: torch.Tensor, target_class: int | None = None) -> tuple[np.ndarray, int]:
    """Grad-CAM on the encoder feature map. Returns heatmap [H,W] in [0,1] (input res) and pred class.

    Requires model.encode(x) -> output with .feature_map (multitask) or a backbone
    classifier with .encoder (baselines). Falls back to last conv via feature map.
    """
    model.eval()
    device = next(model.parameters()).device
    x = x.detach().clone().to(device).requires_grad_(True)
    if hasattr(model, "encode") and hasattr(model, "cls_head"):
        # multitask model: single forward that also returns the feature map
        full = model(x, return_map=True)
        fmap = full["feature_map"]
        fmap.retain_grad()
        logits = full["logits"]
        cls = int(logits.argmax(1).item()) if target_class is None else target_class
        logits[0, cls].backward()
    elif hasattr(model, "encoder") and hasattr(model, "head"):
        enc = model.encoder(x)
        fmap = enc.feature_map
        fmap.retain_grad()
        logits = model.head(enc.pooled)
        cls = int(logits.argmax(1).item()) if target_class is None else target_class
        logits[0, cls].backward()
    else:
        raise TypeError("gradcam requires multitask model (encode+cls_head) or BackboneClassifier (encoder+head)")
    grad = fmap.grad
    if grad is None:
        raise RuntimeError("No gradient on feature map")
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * fmap.detach()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), cls


def mass_in_mask(heat: np.ndarray, gt_mask: np.ndarray) -> float:
    """Fraction of heatmap mass inside GT tumor mask (faithfulness; compare vs uniform)."""
    total = heat.sum()
    if total <= 0:
        return 0.0
    return float(heat[gt_mask.astype(bool)].sum() / total)


def uniform_baseline(gt_mask: np.ndarray) -> float:
    return float(gt_mask.mean())
