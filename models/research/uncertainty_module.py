"""Uncertainty helpers: MC-dropout aggregation wrapper + ensemble disagreement."""
from __future__ import annotations

import numpy as np
import torch


def mc_signals(model, x: torch.Tensor, passes: int = 10) -> dict:
    """MC-dropout signals via model.predict_mc if available (multitask), else manual dropout passes."""
    if hasattr(model, "predict_mc"):
        device = next(model.parameters()).device
        with torch.no_grad():
            r = model.predict_mc(x.to(device), passes=passes)
        return {
            "mc_entropy": np.asarray(r["predictive_entropy"].cpu()),
            "mc_mi": np.asarray(r["mutual_information"].cpu()),
            "mc_mean_probs": np.asarray(r["mean_probabilities"].cpu()),
        }
    raise TypeError("mc_signals requires a multitask model with predict_mc")


def ensemble_disagreement(probs_list: list[np.ndarray]) -> np.ndarray:
    """Per-sample mean std across ensemble members' probability vectors."""
    stack = np.stack([np.asarray(p, dtype=np.float64) for p in probs_list])
    return stack.std(axis=0).mean(axis=1)
