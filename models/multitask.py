"""Proposed model: ReliabilityGatedMultiTaskNet (BRISC 2D paired task).

Forward (explicit, no hooks):
  x -> encoder -> feature map F, pooled g0, skips
  F -> seg decoder -> seg_logits (1ch) -> fg_prob = sigmoid(seg_logits)
  t = TumorPool(F, fg_prob[.detach()])          # predicted-mask pooling (not GT)
  g = MLP-ish projection of g0 handled inside fusion
  [reliability] preliminary concat logits -> disagreement signal -> gate -> fused
  fused -> classification head (+ dropout head for MC-dropout)

Design notes vs. failure modes documented in the old project:
- The predicted soft mask IS consumed by the classifier branch (with optional
  stop-grad), unlike the historical model where seg_mask was never passed.
- Seg claims rest on the U-Net-style decoder with skips, not a 7x7 no-skip head.
- Gate signals are explicit and logged (gate, entropy, fg_mass, disagreement).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import BackboneEncoder
from models.fusion import build_fusion
from models.heads import ClsHead, QualityEstimator, TumorPool, build_seg_decoder


@dataclass
class MultiTaskConfig:
    backbone: str = "densenet121"
    pretrained: bool = True
    num_classes: int = 4
    no_tumor_index: int = 3
    dropout: float = 0.3
    fusion_dim: int = 256
    fusion: str = "reliability"      # reliability | concat | attention
    seg_decoder: str = "unet"        # unet | lightweight
    gate_use_disagreement: bool = True
    gate_use_quality: bool = True
    stop_grad_mask: bool = True
    use_seg_head: bool = True
    use_uncertainty_head: bool = True


def seg_presence(fg_prob: torch.Tensor) -> torch.Tensor:
    """Differentiable tumor-presence score in [0,1] from a foreground prob map.

    Noisy-OR over 8x8 max-pooled map: presence = 1 - exp(sum(log(1-p_i))).
    Empty prediction -> ~0; any confident region -> ->1.
    """
    p = F.max_pool2d(fg_prob.clamp(0.0, 1.0), kernel_size=8, stride=8)
    log_comp = torch.log((1.0 - p + 1e-6).clamp_min(1e-6))
    presence = 1.0 - torch.exp(log_comp.sum(dim=(1, 2, 3)))
    return presence.clamp(0.0, 1.0)  # [B]


class ReliabilityGatedMultiTaskNet(nn.Module):
    def __init__(self, config: MultiTaskConfig):
        super().__init__()
        self.config = config
        self.encoder = BackboneEncoder(config.backbone, pretrained=config.pretrained)
        enc_out = self.encoder.out_channels
        self.global_proj = nn.Sequential(nn.Linear(enc_out, enc_out), nn.BatchNorm1d(enc_out), nn.ReLU(inplace=True))
        self.tumor_pool = TumorPool(enc_out, config.fusion_dim)
        self.seg_decoder = (
            build_seg_decoder(config.seg_decoder, enc_out, self.encoder.skip_channels)
            if config.use_seg_head else None
        )
        self.fusion = build_fusion(
            config.fusion, enc_out, config.fusion_dim, config.fusion_dim,
            use_disagreement=config.gate_use_disagreement, use_quality=config.gate_use_quality,
        )
        self.cls_head = ClsHead(config.fusion_dim, config.num_classes, dropout=config.dropout)
        self.uncertainty_head = (
            nn.Sequential(nn.Dropout(config.dropout), nn.Linear(config.fusion_dim, config.num_classes))
            if config.use_uncertainty_head else None
        )
        # Preliminary head for disagreement signal (reliability fusion only).
        self.prelim = nn.Sequential(
            nn.Linear(enc_out + config.fusion_dim, config.fusion_dim),
            nn.ReLU(inplace=True), nn.Dropout(config.dropout),
            nn.Linear(config.fusion_dim, config.num_classes),
        ) if (config.fusion == "reliability" and config.gate_use_disagreement) else None
        self.quality = QualityEstimator()

    def encode(self, x: torch.Tensor):
        return self.encoder(x)

    def _signals(self, x, fg_prob, enc_pooled, tumor_feat):
        with torch.no_grad():
            p = fg_prob.float().clamp(1e-6, 1 - 1e-6)
            ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / 0.693147  # /ln2 -> [0,1]-ish
            seg_entropy = ent.mean(dim=(1, 2, 3))  # [B]
        fg_mass = fg_prob.float().mean(dim=(1, 2, 3))
        quality = self.quality(x)  # [B,2]
        signals = torch.stack([seg_entropy, fg_mass, torch.zeros_like(fg_mass)], dim=1)
        signals = torch.cat([signals, quality], dim=1)  # [B,5]
        return signals

    def forward(self, x: torch.Tensor, return_map: bool = False) -> dict:
        enc = self.encode(x)
        fmap, pooled, skips = enc.feature_map, enc.pooled, enc.skips
        g_vec = self.global_proj(pooled)

        if self.seg_decoder is not None:
            seg_logits = self.seg_decoder(fmap, skips, x.shape[-2:])
            fg_prob = torch.sigmoid(seg_logits)
        else:
            seg_logits = torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
            fg_prob = torch.sigmoid(seg_logits) * 0.0

        t_vec = self.tumor_pool(fmap, fg_prob.detach() if self.config.stop_grad_mask else fg_prob)

        gate = None
        disagreement = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        if isinstance(self.fusion, nn.Module) and self.config.fusion == "reliability":
            signals = self._signals(x, fg_prob, g_vec, t_vec)
            if self.prelim is not None:
                with torch.no_grad():
                    prelim_logits = self.prelim(torch.cat([g_vec, t_vec], dim=1))
                    probs0 = torch.softmax(prelim_logits.float(), dim=1)
                    p_tumor0 = 1.0 - probs0[:, self.config.no_tumor_index]
                presence = seg_presence(fg_prob.float())
                disagreement = (p_tumor0 - presence).abs()
                signals[:, 2] = disagreement
            fused, gate = self.fusion(g_vec, t_vec, signals)
        else:
            signals = None
            fused = self.fusion(g_vec, t_vec)

        logits = self.cls_head(fused)
        out = {
            "logits": logits,
            "probabilities": torch.softmax(logits.float(), dim=1),
            "seg_logits": seg_logits,
            "fg_prob": fg_prob,
            "fused_features": fused,
            "global_features": g_vec,
            "tumor_features": t_vec,
            "gate": gate,
            "disagreement": disagreement,
            "signals": signals,
        }
        if self.uncertainty_head is not None:
            out["uncertainty_logits"] = self.uncertainty_head(fused)
        if return_map:
            out["feature_map"] = fmap
        return out

    def predict_mc(self, x: torch.Tensor, passes: int = 20) -> dict:
        """MC-dropout: BatchNorm stays in eval mode, only Dropout layers active."""
        was_training = self.training
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                m.train()
        probs_list, fg_list = [], []
        try:
            with torch.no_grad():
                for _ in range(passes):
                    o = self.forward(x)
                    probs_list.append(o["probabilities"].float())
                    fg_list.append(o["fg_prob"].float())
        finally:
            self.train(was_training)
        stacked = torch.stack(probs_list)
        mean_p = stacked.mean(0)
        ent = -(mean_p * (mean_p + 1e-10).log()).sum(1)
        exp_ent = -(stacked * (stacked + 1e-10).log()).sum(2).mean(0)
        return {
            "mean_probabilities": mean_p,
            "predictive_entropy": ent,
            "mutual_information": (ent - exp_ent).clamp_min(0),
            "fg_prob_mean": torch.stack(fg_list).mean(0),
            "fg_prob_std": torch.stack(fg_list).std(0),
        }
