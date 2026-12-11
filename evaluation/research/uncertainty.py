"""Uncertainty evaluation helpers (error-detection AUROC, risk-coverage reuse)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from metrics.metrics import risk_coverage


def error_auroc(scores: np.ndarray, correct: np.ndarray) -> float:
    """AUROC for detecting ERRORS using score (higher = more likely error)."""
    err = (~np.asarray(correct).astype(bool)).astype(int)
    if err.sum() == 0 or err.sum() == len(err):
        return float("nan")
    return float(roc_auc_score(err, np.asarray(scores, dtype=float)))


def selective_summary(scores: np.ndarray, correct: np.ndarray) -> dict:
    """Risk-coverage with score as error score (accept lowest scores first)."""
    return risk_coverage(-np.asarray(scores, dtype=float), np.asarray(correct).astype(bool))
