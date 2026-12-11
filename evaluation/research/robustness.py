"""Robustness summaries from selective-study outputs (MRRS + per-corruption retention)."""
from __future__ import annotations

import numpy as np


def mrrs_from_accuracies(clean_acc: float, corrupted_accs: list[float]) -> float:
    if clean_acc <= 0:
        return float("nan")
    return float(np.mean([a / clean_acc for a in corrupted_accs]))
