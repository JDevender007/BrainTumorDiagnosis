import numpy as np
import torch

from models.research.reliability_estimator import compute_signals


def test_compute_signals_shapes_and_ranges():
    outputs = {
        "probabilities": torch.softmax(torch.randn(3, 4), dim=1),
        "fg_prob": torch.sigmoid(torch.randn(3, 1, 32, 32)),
        "logits": torch.randn(3, 4),
    }
    sig = compute_signals(outputs)
    for k in ("cls_entropy", "maxprob", "seg_entropy", "fg_mass", "disagreement"):
        assert sig[k].shape == (3,), k
    assert torch.all((sig["seg_entropy"] >= 0) & (sig["seg_entropy"] <= 1.01))
    assert torch.all((sig["fg_mass"] >= 0) & (sig["fg_mass"] <= 1))
    assert sig["has_seg"] is True


def test_compute_signals_cls_only():
    outputs = {"probabilities": torch.softmax(torch.randn(2, 4), dim=1), "fg_prob": None, "logits": torch.randn(2, 4)}
    sig = compute_signals(outputs)
    assert sig["has_seg"] is False
    assert torch.all(sig["disagreement"] == 0)
