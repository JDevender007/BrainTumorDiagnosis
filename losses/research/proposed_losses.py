"""Research-phase loss definitions (documentation + optional ablation only).

Primary experiments in this phase are post-hoc selective prediction on
already-trained checkpoints: NO new training loss is used for headline results.
This module formalizes the training objective for completeness/future ablation:

  L_total = L_cls + lambda_seg * L_seg + lambda_cons * L_cons + lambda_unc * L_unc

- L_cls: cross-entropy (label_smoothing=0 in headline protocol)
- L_seg: Dice+BCE on binary fg logits; empty-GT handled by Dice smoothing
- L_cons: tumor-presence consistency (symmetric BCE with stop-gradients):
    p_tumor_cls = 1 - softmax(cls)[NoTumor]; p_seg = noisy-OR presence(fg)
    L_cons = BCE(p_seg, sg(p_tumor_cls)) + BCE(p_tumor_cls, sg(p_seg))
  Empty-mask semantics: no-tumor samples have GT presence 0; supervision comes
  from cls CE (label=NoTumor) + seg loss (empty target), consistency is well-defined.
- L_unc (optional ablation only, lambda_unc=0 in headline): uncertainty-weighted
  task balancing via learned log-variances (Kendall-style), implemented below.

Calibration (temperature) is validation-only post-hoc and NEVER a training loss here.
Gradient flow: L_cons gradients reach both heads (stop-grad on targets prevents collapse);
L_seg gradients reach decoder+encoder; fg pooling uses stop-grad on mask by default
(config stop_grad_mask) so cls loss does not distort the mask directly.
Numerical caveat: noisy-OR presence saturates under diffuse low probabilities
(e.g. uniform fg~0.007 over 784 pooled cells -> presence ~0.995). Trained empty
predictions reach fg~1e-6 where presence~0, so the loss behaves correctly at
trained extremes; selective signals use peak presence instead (reliability_estimator).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from losses.losses import tumor_presence_consistency


def presence_consistency_loss(cls_logits: torch.Tensor, seg_logits: torch.Tensor,
                              no_tumor_index: int = 3) -> torch.Tensor:
    """Tumor-presence consistency (see module docstring). seg_logits [B,1,H,W]."""
    return tumor_presence_consistency(cls_logits, seg_logits, no_tumor_index)


def uncertainty_weighted_total(losses: dict[str, torch.Tensor], log_vars: dict[str, torch.Tensor]) -> torch.Tensor:
    """L = sum_k exp(-s_k) * L_k + s_k  (learned log-variance weighting, optional ablation)."""
    total = None
    for k, l in losses.items():
        term = torch.exp(-log_vars[k]) * l + log_vars[k]
        total = term if total is None else total + term
    return total
