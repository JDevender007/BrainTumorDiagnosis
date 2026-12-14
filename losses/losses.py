"""Loss functions.

Classification: CE / weighted CE / focal.
Segmentation (2D): Dice, BCE, Dice+BCE on binary logits.
Segmentation (3D multiclass): Dice+CE.
Cross-task consistency: tumor-presence alignment (redesigned to fix the
historical flaw of aligning tumor-type probabilities with segmentation
region probabilities, which are different label spaces).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.multitask import seg_presence


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=1)
        p = log_p.exp()
        if self.label_smoothing > 0:
            n = logits.shape[1]
            y = torch.full_like(p, self.label_smoothing / n)
            y.scatter_(1, targets.unsqueeze(1), 1 - self.label_smoothing + self.label_smoothing / n)
        else:
            y = F.one_hot(targets, logits.shape[1]).float()
        focal = (1 - p) ** self.gamma
        return -(focal * y * log_p).sum(1).mean()


def _cls_loss(kind: str, logits, targets, class_weights=None, label_smoothing: float = 0.0):
    if kind == "focal":
        return FocalLoss(label_smoothing=label_smoothing)(logits, targets)
    if class_weights is not None:
        class_weights = class_weights.to(logits.device)
    return F.cross_entropy(logits.float(), targets, weight=class_weights, label_smoothing=label_smoothing)


def dice_bce_loss(seg_logits: torch.Tensor, mask: torch.Tensor, mode: str = "dice_bce") -> torch.Tensor:
    """Binary seg loss. seg_logits [B,1,H,W], mask [B,H,W] {0,1}."""
    prob = torch.sigmoid(seg_logits.float())
    tgt = mask.float().unsqueeze(1)
    dims = (1, 2, 3)
    inter = (prob * tgt).sum(dims)
    denom = prob.sum(dims) + tgt.sum(dims)
    dice = 1.0 - ((2 * inter + 1e-5) / (denom + 1e-5)).mean()
    loss = torch.tensor(0.0, device=seg_logits.device, dtype=seg_logits.dtype)
    if mode in ("dice", "dice_bce"):
        loss = loss + dice
    if mode in ("bce", "dice_bce"):
        loss = loss + F.binary_cross_entropy_with_logits(seg_logits.float(), tgt)
    return loss


def multiclass_dice_ce(logits: torch.Tensor, targets: torch.Tensor, include_background: bool = True) -> torch.Tensor:
    """Dice+CE for 3D BraTS. logits [B,C,D,H,W], targets [B,D,H,W] long."""
    prob = torch.softmax(logits.float(), dim=1)
    C = logits.shape[1]
    tgt = F.one_hot(targets.long(), C).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (prob * tgt).sum(dims)
    denom = prob.sum(dims) + tgt.sum(dims)
    dice_per = (2 * inter + 1e-5) / (denom + 1e-5)
    if not include_background:
        dice_per = dice_per[1:]
    dice = 1.0 - dice_per.mean()
    ce = F.cross_entropy(logits.float(), targets.long())
    return 0.5 * dice + 0.5 * ce


def generalized_dice_loss(logits: torch.Tensor, targets: torch.Tensor, include_background: bool = True) -> torch.Tensor:
    """Multiclass Generalized Dice (Sudre et al.): inverse-volume class weights.

    logits [B,C,...], targets [B,...] long. Returns 1 - weighted Dice in [0,1].
    """
    prob = torch.softmax(logits.float(), dim=1)
    C = logits.shape[1]
    tgt = F.one_hot(targets.long(), C)
    # move channel dim to 1 regardless of spatial rank
    tgt = tgt.movedim(-1, 1).float()
    dims = tuple(range(2, prob.ndim))
    inter = (prob * tgt).sum(dim=(0,) + dims)          # [C]
    denom = (prob + tgt).sum(dim=(0,) + dims)          # [C]
    if include_background:
        inter, denom = inter, denom
    else:
        inter, denom = inter[1:], denom[1:]
    gt_vol = tgt.sum(dim=(0,) + dims)  # [C] (already sliced if include_background=False via inter slice? recompute below)
    if not include_background:
        gt_vol = tgt.sum(dim=(0,) + dims)[1:]
    # Sudre weights from GT volumes; classes absent from GT are excluded
    # (their 1/0 weight would otherwise dominate) — documented behaviour.
    w = torch.where(gt_vol > 0, 1.0 / (gt_vol + 1e-6), torch.zeros_like(gt_vol))
    w = w / (w.sum() + 1e-6)
    gdice = 2.0 * (w * inter).sum() / ((w * denom).sum() + 1e-6)
    return 1.0 - gdice


def tumor_presence_consistency(cls_logits: torch.Tensor, seg_logits: torch.Tensor,
                               no_tumor_index: int = 3, confidence_weighted: bool = False) -> torch.Tensor:
    """Align classifier tumor-presence with segmentation tumor-presence.

    p_cls_tumor  = 1 - softmax(cls)[no_tumor]
    p_seg_tumor  = noisy-OR presence of foreground prob map (seg_presence)
    Loss = BCE(p_seg, stopgrad(p_cls)) + BCE(p_cls, stopgrad(p_seg)),
    optionally weighted by classifier confidence on the seg-directed term.
    Empty-mask (no-tumor) samples are well-defined: both terms push presence->0.
    """
    probs = torch.softmax(cls_logits.float(), dim=1)
    p_cls = (1.0 - probs[:, no_tumor_index]).clamp(1e-6, 1 - 1e-6)
    fg = torch.sigmoid(seg_logits.float())
    p_seg = seg_presence(fg).clamp(1e-6, 1 - 1e-6)
    def bce(pred, target):
        return -(target * pred.log() + (1 - target) * (1 - pred).log())
    loss_seg_dir = bce(p_seg, p_cls.detach())
    loss_cls_dir = bce(p_cls, p_seg.detach())
    if confidence_weighted:
        conf = probs.max(dim=1).values.detach()
        loss_seg_dir = loss_seg_dir * conf
    return (loss_seg_dir + loss_cls_dir).mean()


class MultiTaskLoss2D(nn.Module):
    """Configurable total: w_cls*L_cls + w_seg*L_seg + w_cons*L_cons + w_rel*L_rel."""

    def __init__(self, cls_kind: str = "cross_entropy", seg_mode: str = "dice_bce",
                 cls_weight: float = 1.0, seg_weight: float = 0.5,
                 consistency_weight: float = 0.0, reliability_weight: float = 0.0,
                 label_smoothing: float = 0.0, no_tumor_index: int = 3,
                 weighting: str = "fixed", class_weights=None):
        super().__init__()
        self.cls_kind = cls_kind
        self.seg_mode = seg_mode
        self.weights = {"cls": cls_weight, "seg": seg_weight, "cons": consistency_weight, "rel": reliability_weight}
        self.label_smoothing = label_smoothing
        self.no_tumor_index = no_tumor_index
        self.class_weights = class_weights
        self.weighting = weighting
        if weighting == "uncertainty":
            self.log_vars = nn.Parameter(torch.zeros(4))  # cls, seg, cons, rel

    def forward(self, outputs: dict, labels: torch.Tensor, masks: torch.Tensor | None = None) -> dict:
        device = labels.device
        l_cls = _cls_loss(self.cls_kind, outputs["logits"], labels, self.class_weights, self.label_smoothing)
        l_seg = torch.zeros((), device=device)
        if masks is not None and outputs.get("seg_logits") is not None:
            l_seg = dice_bce_loss(outputs["seg_logits"], masks, self.seg_mode)
        l_cons = torch.zeros((), device=device)
        if self.weights["cons"] > 0 and outputs.get("seg_logits") is not None:
            l_cons = tumor_presence_consistency(outputs["logits"], outputs["seg_logits"], self.no_tumor_index)
        l_rel = torch.zeros((), device=device)
        gate = outputs.get("gate")
        if self.weights["rel"] > 0 and gate is not None and masks is not None and outputs.get("fg_prob") is not None:
            # Reliability target (train-only): 1 if predicted mask IoU with GT > 0.5, else 0.
            with torch.no_grad():
                pred = (outputs["fg_prob"].float()[:, 0] > 0.5).float()
                gt = masks.float()
                inter = (pred * gt).sum(dim=(1, 2))
                union = (pred + gt).clamp(max=1).sum(dim=(1, 2))
                iou = inter / (union + 1e-6)
                # Both-empty case: IoU=0/eps=0, but empty agreement is reliable -> target 1.
                both_empty = (union == 0)
                target = torch.where(both_empty, torch.ones_like(iou), (iou > 0.5).float())
            g = gate.squeeze(1).clamp(1e-6, 1 - 1e-6).float()
            l_rel = -(target * g.log() + (1 - target) * (1 - g).log()).mean()
        losses = {"cls": l_cls, "seg": l_seg, "cons": l_cons, "rel": l_rel}
        if self.weighting == "uncertainty":
            keys = ["cls", "seg", "cons", "rel"]
            total = sum(torch.exp(-self.log_vars[i]) * losses[k] + self.log_vars[i] for i, k in enumerate(keys)
                        if self.weights[k] > 0 or k == "cls")
        else:
            total = sum(self.weights[k] * losses[k] for k in losses)
        out = {"total": total}
        out.update({f"l_{k}": v for k, v in losses.items()})
        return out
