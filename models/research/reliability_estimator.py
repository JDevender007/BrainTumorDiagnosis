"""Per-sample reliability signals from multitask outputs.

Signals (all [B] tensors):
- cls_entropy: predictive entropy of classification probs (nats)
- maxprob:     top-class probability
- seg_entropy: mean Bernoulli entropy of fg_prob / ln2, in [0,1]
- fg_mass:     mean foreground probability over pixels
- presence_seg: PEAK foreground probability (max over pixels) — "segmentation's most
  confident tumor pixel". NOTE: differs from the multitask gate's internal noisy-OR
  presence (models.multitask.seg_presence), which saturates under diffuse low probs
  (784 pooled cells); peak presence is robust for selective scoring.
- disagreement: |p_cls_tumor - presence_seg|, p_cls_tumor = 1 - p(No Tumor)
For classification-only models fg_prob is None -> seg signals are zeros and
`has_seg` flag in the returned dict is False.
"""
from __future__ import annotations

import torch

from models.multitask import seg_presence

SIGNAL_NAMES = ("cls_entropy", "maxprob", "seg_entropy", "fg_mass", "presence_seg", "disagreement")


def compute_signals(outputs: dict, no_tumor_index: int = 3) -> dict:
    probs = outputs["probabilities"].float()
    cls_entropy = -(probs * (probs + 1e-10).log()).sum(1)
    maxprob = probs.max(1).values
    p_tumor = 1.0 - probs[:, no_tumor_index]
    fg = outputs.get("fg_prob")
    if fg is not None:
        p = fg.float().clamp(1e-6, 1 - 1e-6)
        seg_entropy = (-(p * p.log() + (1 - p) * (1 - p).log()) / 0.693147).mean(dim=(1, 2, 3))
        fg_mass = fg.float().mean(dim=(1, 2, 3))
        presence = fg.float().amax(dim=(1, 2, 3))  # peak-based presence (selective scoring)
        disagreement = (p_tumor - presence).abs()
        has_seg = True
    else:
        seg_entropy = torch.zeros_like(cls_entropy)
        fg_mass = torch.zeros_like(cls_entropy)
        presence = torch.zeros_like(cls_entropy)
        disagreement = torch.zeros_like(cls_entropy)
        has_seg = False
    return {
        "cls_entropy": cls_entropy,
        "maxprob": maxprob,
        "seg_entropy": seg_entropy,
        "fg_mass": fg_mass,
        "presence_seg": presence,
        "disagreement": disagreement,
        "p_tumor_cls": p_tumor,
        "has_seg": has_seg,
    }
