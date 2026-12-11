"""Calibration extensions: adaptive (equal-mass) ECE and classwise ECE."""
from __future__ import annotations

import numpy as np


def adaptive_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-mass bins (quantile binning by confidence)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    order = np.argsort(conf)
    conf_s, corr_s = conf[order], correct[order]
    bins = np.array_split(np.arange(len(conf_s)), n_bins)
    ece = 0.0
    for b in bins:
        if len(b):
            ece += len(b) / len(conf_s) * abs(corr_s[b].mean() - conf_s[b].mean())
    return float(ece)


def classwise_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Mean per-class (one-vs-rest) ECE over classes."""
    C = probs.shape[1]
    vals = []
    edges = np.linspace(0, 1, n_bins + 1)
    for c in range(C):
        p = probs[:, c]
        y = (labels == c).astype(float)
        ece = 0.0
        for i in range(n_bins):
            m = (p > edges[i]) & (p <= edges[i + 1])
            if m.any():
                ece += m.mean() * abs(y[m].mean() - p[m].mean())
        vals.append(ece)
    return float(np.mean(vals))
