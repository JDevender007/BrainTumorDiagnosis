"""Statistical helpers (re-export paired bootstrap/McNemar/Holm + Dice paired test)."""
from __future__ import annotations

import numpy as np

from evaluation.statistics import holm_correct, mcnemar_test, paired_bootstrap_ci

__all__ = ["paired_bootstrap_ci", "mcnemar_test", "holm_correct", "paired_dice_bootstrap"]


def paired_dice_bootstrap(dice_a: np.ndarray, dice_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap on per-sample Dice (image-level unit for BRISC; patient-level only if caller passes per-patient aggregates)."""
    return paired_bootstrap_ci(np.asarray(dice_a, dtype=float), np.asarray(dice_b, dtype=float),
                               n_boot=n_boot, seed=seed)
