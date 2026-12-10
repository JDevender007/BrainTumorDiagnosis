"""Uncertainty & calibration: temperature scaling, MC-dropout aggregation, ensembles, selective risk."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_temperature(logits: np.ndarray, labels: np.ndarray, device: str = "cpu") -> float:
    """Fit scalar temperature on validation logits by NLL (LBFGS). Returns T>0."""
    lo = torch.tensor(logits, dtype=torch.float32, device=device)
    la = torch.tensor(labels, dtype=torch.long, device=device)
    log_t = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lo / log_t.exp(), la)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().detach().cpu())


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(T), 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ensemble_probs(probs_list: list[np.ndarray]) -> np.ndarray:
    """Mean of per-model probability arrays (deep ensemble)."""
    return np.mean(np.stack([np.asarray(p) for p in probs_list]), axis=0)


def mc_predict(model: nn.Module, batches: list[torch.Tensor], device, passes: int = 20) -> dict:
    """MC-dropout over pre-loaded image batches (model must be multitask with predict_mc
    or a dict-contract model with Dropout layers). Returns mean probs + entropy/MI arrays."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            m.train()
    all_probs = []
    with torch.no_grad():
        for _ in range(passes):
            ps = []
            for x in batches:
                out = model(x.to(device))
                if isinstance(out, dict):
                    p = out.get("probabilities")
                    if p is None:
                        p = torch.softmax(out["logits"].float(), dim=1)
                else:
                    p = torch.softmax(out.float(), dim=1)
                ps.append(p.float().cpu().numpy())
            all_probs.append(np.concatenate(ps))
    stacked = np.stack(all_probs)
    mean_p = stacked.mean(0)
    ent = -(mean_p * np.log(mean_p + 1e-10)).sum(1)
    exp_ent = -(stacked * np.log(stacked + 1e-10)).sum(2).mean(0)
    mi = np.clip(ent - exp_ent, 0, None)
    # restore eval for dropout modules
    model.eval()
    return {"mean_probs": mean_p, "predictive_entropy": ent, "mutual_information": mi,
            "stacked": stacked}
