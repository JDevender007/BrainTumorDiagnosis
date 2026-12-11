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


def _cam_from_feature_scores(score_grads, fmap):
    """Shared Grad-CAM++ weighting: alpha from 2nd-order approx via grad^2 weights."""
    g = score_grads
    denom = 2 * g + (g * g * fmap).sum(dim=(2, 3), keepdim=True) + 1e-8
    alpha = (g * g) / denom
    weights = (alpha * g).sum(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * fmap).sum(1, keepdim=True))
    return cam


def gradcam_plusplus(model, x: torch.Tensor, target_class: int | None = None) -> tuple[np.ndarray, int]:
    """Grad-CAM++ on multitask/BackboneClassifier feature map (see gradcam contract)."""
    model.eval()
    device = next(model.parameters()).device
    x = x.detach().clone().to(device).requires_grad_(True)
    if hasattr(model, "encode") and hasattr(model, "cls_head"):
        full = model(x, return_map=True); fmap = full["feature_map"]; logits = full["logits"]
    elif hasattr(model, "encoder") and hasattr(model, "head"):
        enc = model.encoder(x); fmap = enc.feature_map; logits = model.head(enc.pooled)
    else:
        raise TypeError("gradcam_plusplus requires multitask or BackboneClassifier")
    fmap.retain_grad()
    cls = int(logits.argmax(1).item()) if target_class is None else target_class
    logits[0, cls].backward()
    cam = _cam_from_feature_scores(fmap.grad, fmap.detach())
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min(); cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), cls


def integrated_gradients(score_fn, x: torch.Tensor, target_class: int, steps: int = 20, baseline: torch.Tensor | None = None) -> np.ndarray:
    """Integrated Gradients for callable score_fn(x)->logits [1,C]. Returns [C,H,W] signed attributions."""
    device = x.device
    base = torch.zeros_like(x) if baseline is None else baseline.to(device)
    alphas = torch.linspace(0, 1, steps + 1, device=device)
    grads = []
    for a in alphas[1:]:
        xi = (base + a * (x - base)).detach().requires_grad_(True)
        out = score_fn(xi)
        out[0, target_class].backward()
        grads.append(xi.grad.detach())
    avg_grad = torch.stack(grads).mean(0)
    return ((x - base) * avg_grad)[0].detach().cpu().numpy()


def occlusion_sensitivity(score_fn, x: torch.Tensor, target_class: int, patch: int = 32, stride: int = 32, fill: float = 0.0) -> np.ndarray:
    """Occlusion sensitivity map [H,W] (drop in target logit per patch). Single image [1,C,H,W]."""
    H, W = x.shape[-2], x.shape[-1]
    base_score = float(score_fn(x.detach())[0, target_class].item())
    heat = np.zeros((H, W), dtype=np.float64); cnt = np.zeros((H, W), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, H, stride):
            for j in range(0, W, stride):
                xo = x.detach().clone()
                xo[..., i:i + patch, j:j + patch] = fill
                s = float(score_fn(xo)[0, target_class].item())
                heat[i:i + patch, j:j + patch] += base_score - s
                cnt[i:i + patch, j:j + patch] += 1
    return heat / np.maximum(cnt, 1)


def mass_in_mask(heat: np.ndarray, gt_mask: np.ndarray) -> float:
    """Fraction of heatmap mass inside GT tumor mask (faithfulness; compare vs uniform)."""
    total = heat.sum()
    if total <= 0:
        return 0.0
    return float(heat[gt_mask.astype(bool)].sum() / total)


def uniform_baseline(gt_mask: np.ndarray) -> float:
    return float(gt_mask.mean())
