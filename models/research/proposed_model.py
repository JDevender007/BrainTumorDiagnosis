"""Proposed research model = verified multitask architecture + disagreement selective layer.

No new trainable architecture is claimed. `SelectiveMultitaskModel` wraps an
existing ReliabilityGatedMultiTaskNet checkpoint and exposes:
- forward(x) -> original dict (logits/probabilities/seg_logits/fg_prob/gate...)
- signals(x) -> per-sample reliability signals incl. cross-task disagreement
- abstain decision via a validation-fitted AbstentionModel (post-hoc)

Mathematical definition (per sample):
  p_cls      = softmax(cls_logits)                      [4]
  p_tumor    = 1 - p_cls[NoTumor]
  fg         = sigmoid(seg_logits)                      [1,H,W]
  presence   = 1 - exp( sum_{8x8 pooled} log(1-fg) )    in [0,1]  (noisy-OR)
  disagree   = |p_tumor - presence|
  H_cls      = -sum_c p_cls log p_cls
  H_seg      = mean_pix BernoulliEntropy(fg) / ln2
  score(x)   = sigma( w^T z([H_cls, H_seg, disagree, fg_mass, maxprob]) + b )   (val-fitted)
  accept     = score(x) <= tau(coverage)   (tau from validation only)
Gradient flow: abstention model is post-hoc (no gradient into encoder/heads);
multitask training losses unchanged from verified project.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
from models.research.reliability_estimator import compute_signals


class SelectiveMultitaskModel(nn.Module):
    def __init__(self, config: MultiTaskConfig):
        super().__init__()
        self.backbone = ReliabilityGatedMultiTaskNet(config)
        self.config = config

    def forward(self, x: torch.Tensor) -> dict:
        return self.backbone(x)

    @torch.no_grad()
    def signals(self, x: torch.Tensor) -> dict:
        outputs = self.backbone(x)
        return compute_signals(outputs, no_tumor_index=self.config.no_tumor_index)

    def load_checkpoint(self, path: str, device) -> None:
        ck = torch.load(path, map_location=device, weights_only=False)
        state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        self.backbone.load_state_dict(state)
