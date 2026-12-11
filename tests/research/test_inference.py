import numpy as np
import torch

from models.research.selective_prediction import fit_abstention_model, single_signal_scores


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    signals = {
        "cls_entropy": rng.random(n) * 1.5,
        "maxprob": rng.random(n) * 0.5 + 0.5,
        "seg_entropy": rng.random(n) * 0.3,
        "fg_mass": rng.random(n) * 0.2,
        "disagreement": rng.random(n) * 0.4,
    }
    # errors more likely for high entropy/disagreement samples
    score = signals["cls_entropy"] + 2 * signals["disagreement"] + rng.random(n) * 0.5
    errors = (score > np.quantile(score, 0.85)).astype(int)
    return signals, errors


def test_abstention_fit_and_thresholds():
    sig, err = _synthetic()
    m = fit_abstention_model(sig, err, ("cls_entropy", "seg_entropy", "disagreement", "fg_mass", "maxprob"))
    s = m.predict_score(sig)
    assert s.shape == (400,) and np.all((s >= 0) & (s <= 1))
    for cov in (0.80, 0.90, 0.95):
        acc_mask = m.accept_mask(sig, cov)
        assert 0.7 < acc_mask.mean() < 1.0
    # threshold monotonicity: higher coverage -> higher threshold
    assert m.thresholds[0.80] <= m.thresholds[0.90] <= m.thresholds[0.95]


def test_single_signal_scores_keys():
    sig, _ = _synthetic(n=10)
    out = single_signal_scores(sig)
    assert set(out) == {"neg_maxprob", "cls_entropy", "seg_entropy", "disagreement", "fg_mass_dev"}
    assert np.allclose(out["neg_maxprob"], -sig["maxprob"])
