"""Research extension: disagreement-aware selective prediction (Phase 3).

The underlying multitask architecture is unchanged from the verified project
(models.multitask.ReliabilityGatedMultiTaskNet). The research contribution
under test is post-hoc: cross-task disagreement as an abstention signal,
evaluated under corruption with de-duplicated test reporting.
"""
from models.research.reliability_estimator import compute_signals, SIGNAL_NAMES
from models.research.selective_prediction import AbstentionModel, fit_abstention_model

__all__ = ["compute_signals", "SIGNAL_NAMES", "AbstentionModel", "fit_abstention_model"]
