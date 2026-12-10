"""Robustness evaluation: run a trained 2D model over the corruption grid."""
from __future__ import annotations

import numpy as np
import torch

from datasets.corruptions import CORRUPTIONS, corruption_grid
from metrics.metrics import classification_report

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def denormalize(x_norm: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(x_norm.device)
    std = IMAGENET_STD.to(x_norm.device)
    return (x_norm * std + mean).clamp(0.0, 1.0)


def renormalize(x01: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(x01.device)
    std = IMAGENET_STD.to(x01.device)
    return (x01 - mean) / std


@torch.no_grad()
def predict_probs(model, images_norm: list[torch.Tensor], device) -> np.ndarray:
    model.eval()
    outs = []
    for x in images_norm:
        out = model(x.to(device))
        if isinstance(out, dict):
            p = out.get("probabilities")
            if p is None:
                p = torch.softmax(out["logits"].float(), dim=1)
        else:
            p = torch.softmax(out.float(), dim=1)
        outs.append(p.float().cpu().numpy())
    return np.concatenate(outs)


def robustness_sweep(model, images_norm: list[torch.Tensor], labels: np.ndarray, device, seed: int = 0) -> dict:
    """Returns clean accuracy, per-corruption accuracies, and MRRS (mean retention ratio)."""
    clean_probs = predict_probs(model, images_norm, device)
    clean_acc = float((clean_probs.argmax(1) == labels).mean())
    results = {"clean_accuracy": clean_acc, "corruptions": []}
    ratios = []
    for cell in corruption_grid():
        fn, _ = CORRUPTIONS[cell["corruption"]]
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed * 1000 + int(cell["severity"]) * 17 + hash(cell["corruption"]) % 997)
        corrupted = []
        for x in images_norm:
            x01 = denormalize(x.cpu())
            g = torch.Generator()
            g.manual_seed(seed * 7919 + int(cell["severity"]) * 131 + len(corrupted))
            xc = fn(x01, cell["level"], g)
            corrupted.append(renormalize(xc))
        probs = predict_probs(model, corrupted, device)
        acc = float((probs.argmax(1) == labels).mean())
        results["corruptions"].append({**cell, "accuracy": acc})
        ratios.append(acc / clean_acc if clean_acc > 0 else float("nan"))
    results["mrrs"] = float(np.nanmean(ratios))
    results["corruption_grid"] = corruption_grid()
    return results
