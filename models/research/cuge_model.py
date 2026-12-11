"""CUGE: Counterfactual-Utility-Gated Exchange multitask model (Master R&D Phase 3).

Distinction from prior art (see reports/literature_review.md):
- Ren et al. MICCAI 2023 (UML): evidential confidence + Uncertainty Instructor screens masks.
- This project's falsified ReliabilityGatedMultiTaskNet: global scalar gate supervised by IoU>0.5.
- CUGE (proposed, UNVALIDATED): SPATIAL exchange weights conditioned on segmentation
  uncertainty, and an auxiliary utility head supervised by a COUNTERFACTUAL target:
  utility = sigmoid(CE_without_seg_features - CE_with_seg_features) computed with
  stop-gradient head-only passes (optionally on corrupted inputs). The mechanism is the
  supervision signal, not the (standard) encoder/decoder/fusion components.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.losses import dice_bce_loss
from models.encoders import BackboneEncoder
from models.heads import ClsHead, build_seg_decoder


@dataclass
class CUGEConfig:
    backbone: str = "densenet121"
    pretrained: bool = False
    num_classes: int = 4
    fusion_dim: int = 256
    dropout: float = 0.3
    use_exchange: bool = True        # ablation: False -> uniform pooling of F
    use_uncertainty: bool = True     # ablation: False -> weight from fg_prob only
    stop_grad_mask: bool = True


class CUGEModel(nn.Module):
    def __init__(self, config: CUGEConfig):
        super().__init__()
        self.config = config
        self.encoder = BackboneEncoder(config.backbone, pretrained=config.pretrained)
        enc_out = self.encoder.out_channels
        self.seg_decoder = build_seg_decoder("unet", enc_out, self.encoder.skip_channels)
        self.global_proj = nn.Sequential(nn.Linear(enc_out, config.fusion_dim), nn.ReLU(inplace=True))
        self.tumor_proj = nn.Sequential(nn.Linear(enc_out, config.fusion_dim), nn.ReLU(inplace=True))
        # spatial exchange weight: 1x1 conv over [uncertainty, fg] channels
        in_ch = 2 if config.use_uncertainty else 1
        self.exchange = nn.Conv2d(in_ch, 1, kernel_size=1)
        # utility head input: [mean uncertainty, fg mass, cls entropy] computed in forward
        self.utility_head = nn.Sequential(nn.Linear(3, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
        self.cls_head = ClsHead(2 * config.fusion_dim, config.num_classes, dropout=config.dropout)

    def encode(self, x: torch.Tensor):
        return self.encoder(x)

    def forward(self, x: torch.Tensor, return_map: bool = False) -> dict:
        enc = self.encode(x)
        fmap, pooled, skips = enc.feature_map, enc.pooled, enc.skips
        seg_logits = self.seg_decoder(fmap, skips, x.shape[-2:])
        fg_prob = torch.sigmoid(seg_logits)
        fg_small = F.interpolate(fg_prob, size=fmap.shape[-2:], mode="bilinear", align_corners=False)
        if self.config.stop_grad_mask:
            fg_small = fg_small.detach()
        p = fg_small.float().clamp(1e-6, 1 - 1e-6)
        unc = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / 0.6931471805599453  # [B,1,h,w] in [0,1]
        if self.config.use_exchange:
            feats = torch.cat([unc, fg_small], dim=1) if self.config.use_uncertainty else fg_small
            a = torch.sigmoid(self.exchange(feats.float()))  # [B,1,h,w]
        else:
            a = torch.ones_like(fg_small)
        denom = a.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        t_vec = self.tumor_proj((fmap.float() * a).sum(dim=(2, 3)) / denom.squeeze(-1).squeeze(-1))
        g_vec = self.global_proj(pooled)
        fused = torch.cat([g_vec, t_vec], dim=1)
        logits = self.cls_head(fused)
        probs = torch.softmax(logits.float(), dim=1)
        with torch.no_grad():
            cls_ent = -(probs * (probs + 1e-10).log()).sum(1) / 1.3862943611198906  # /ln4 ->[0,1]
            sig = torch.stack([unc.mean(dim=(1, 2, 3)), fg_small.float().mean(dim=(1, 2, 3)), cls_ent], dim=1)
        utility_logit = self.utility_head(sig.float()).squeeze(1)
        out = {
            "logits": logits,
            "probabilities": probs,
            "seg_logits": seg_logits,
            "fg_prob": fg_prob,
            "fused_features": fused,
            "global_features": g_vec,
            "tumor_features": t_vec,
            "gate": a.mean(dim=(2, 3, 4) if a.ndim == 4 else (1, 2)).reshape(-1, 1, 1, 1) if False else a.mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1),
            "exchange_weights": a,
            "uncertainty_map": unc,
            "utility_logit": utility_logit,
            "signals": sig,
        }
        if return_map:
            out["feature_map"] = fmap
        return out

    @torch.no_grad()
    def counterfactual_utility_target(self, outputs: dict, labels: torch.Tensor) -> torch.Tensor:
        """Target in [0,1]: sigmoid(CE_without_seg - CE_with_seg) per sample (stop-grad)."""
        fused = outputs["fused_features"]
        half = fused.shape[1] // 2
        fused_with = fused
        fused_without = torch.cat([fused[:, :half], torch.zeros_like(fused[:, half:])], dim=1)
        ce_with = F.cross_entropy(self.cls_head(fused_with).float(), labels, reduction="none")
        ce_without = F.cross_entropy(self.cls_head(fused_without).float(), labels, reduction="none")
        return torch.sigmoid(ce_without - ce_with)


def cuge_loss(model: CUGEModel, outputs: dict, labels: torch.Tensor, masks: torch.Tensor | None = None,
              lambda_seg: float = 0.5, lambda_utility: float = 0.5) -> dict:
    """L = CE + lambda_seg*(Dice+BCE) + lambda_utility*BCE(utility, counterfactual target)."""
    l_cls = F.cross_entropy(outputs["logits"].float(), labels)
    l_seg = dice_bce_loss(outputs["seg_logits"], masks, "dice_bce") if masks is not None else torch.zeros((), device=labels.device)
    target = model.counterfactual_utility_target(outputs, labels)
    l_util = F.binary_cross_entropy_with_logits(outputs["utility_logit"].float(), target.float())
    total = l_cls + lambda_seg * l_seg + lambda_utility * l_util
    return {"total": total, "l_cls": l_cls, "l_seg": l_seg, "l_utility": l_util}
