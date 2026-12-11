"""Validation-fitted abstention model (post-hoc, no test tuning).

Fit: logistic regression P(error | signals) on VALIDATION-clean signals only.
Threshold: chosen on validation to hit target coverage (fraction accepted).
Apply: fixed model + threshold to corrupted validation and test partitions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class AbstentionModel:
    feature_names: tuple[str, ...]
    pipeline: object = None  # fitted sklearn Pipeline
    thresholds: dict | None = None  # coverage -> score threshold (abstain if score > thr)

    def fit(self, signals: dict[str, np.ndarray], errors: np.ndarray) -> "AbstentionModel":
        X = np.stack([np.asarray(signals[k], dtype=float) for k in self.feature_names], axis=1)
        y = np.asarray(errors).astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("Abstention fit needs both correct and incorrect validation samples")
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        self.pipeline.fit(X, y)
        scores = self.predict_score(signals)
        self.thresholds = {}
        for cov in (0.80, 0.90, 0.95):
            # abstain on highest-score (1-cov) fraction of validation
            self.thresholds[cov] = float(np.quantile(scores, cov))
        return self

    def predict_score(self, signals: dict[str, np.ndarray]) -> np.ndarray:
        X = np.stack([np.asarray(signals[k], dtype=float) for k in self.feature_names], axis=1)
        return self.pipeline.predict_proba(X)[:, 1]

    def accept_mask(self, signals: dict[str, np.ndarray], coverage: float = 0.90) -> np.ndarray:
        thr = self.thresholds[coverage]
        return self.predict_score(signals) <= thr


def fit_abstention_model(signals: dict[str, np.ndarray], errors: np.ndarray,
                         feature_names: tuple[str, ...]) -> AbstentionModel:
    return AbstentionModel(feature_names=tuple(feature_names)).fit(signals, errors)


def single_signal_scores(signals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Error scores where HIGHER = more likely error (for AUROC/AURC; lower prob accepted first)."""
    return {
        "neg_maxprob": -np.asarray(signals["maxprob"]),
        "cls_entropy": np.asarray(signals["cls_entropy"]),
        "seg_entropy": np.asarray(signals["seg_entropy"]),
        "disagreement": np.asarray(signals["disagreement"]),
        "fg_mass_dev": np.abs(np.asarray(signals["fg_mass"]) - 0.5),
    }
