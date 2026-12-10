"""Feature fusion variants.

- concat:      projected [g;t] -> MLP (baseline)
- attention:   free 2-way softmax weights over projected g,t (baseline comparator)
- reliability: gate conditioned on explicit reliability signals (proposed):
               [ seg_entropy_norm, fg_mass, disagreement, quality_contrast, quality_sharpness ]
               fused = LN( gate * t' + (1-gate) * g' ), gate in (0,1) per sample.
The gate is a *scalar* mix coefficient, deliberately constrained: the claim
under test is reliability conditioning, not arbitrary feature reweighting.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    def __init__(self, global_dim: int, tumor_dim: int, fusion_dim: int):
        super().__init__()
        self.g = nn.Linear(global_dim, fusion_dim)
        self.t = nn.Linear(tumor_dim, fusion_dim)
        self.out = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.LayerNorm(fusion_dim))

    def forward(self, g, t):
        return self.out(torch.cat([self.g(g), self.t(t)], dim=1))


class AttentionFusion(nn.Module):
    def __init__(self, global_dim: int, tumor_dim: int, fusion_dim: int):
        super().__init__()
        self.g = nn.Linear(global_dim, fusion_dim)
        self.t = nn.Linear(tumor_dim, fusion_dim)
        self.attn = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.ReLU(inplace=True), nn.Linear(fusion_dim, 2))
        self.norm = nn.LayerNorm(fusion_dim)

    def forward(self, g, t):
        gp, tp = self.g(g), self.t(t)
        w = torch.softmax(self.attn(torch.cat([gp, tp], dim=1)), dim=1)
        return self.norm(w[:, 0:1] * gp + w[:, 1:2] * tp)


class ReliabilityFusion(nn.Module):
    # signals: [seg_entropy_norm, fg_mass, disagreement, quality_contrast, quality_sharpness]
    N_SIGNALS = 5

    def __init__(self, global_dim: int, tumor_dim: int, fusion_dim: int, use_disagreement: bool = True, use_quality: bool = True):
        super().__init__()
        self.g = nn.Linear(global_dim, fusion_dim)
        self.t = nn.Linear(tumor_dim, fusion_dim)
        self.norm = nn.LayerNorm(fusion_dim)
        self.use_disagreement = use_disagreement
        self.use_quality = use_quality
        self.gate = nn.Sequential(
            nn.Linear(self.N_SIGNALS, 32), nn.ReLU(inplace=True), nn.Linear(32, 1),
        )
        # Zero-init last layer so initial gate ~= 0.5 (neutral starting point).
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, g, t, signals: torch.Tensor):
        gp, tp = self.g(g), self.t(t)
        sig = signals.clone()
        if not self.use_disagreement:
            sig[:, 2] = 0.0
        if not self.use_quality:
            sig[:, 3:] = 0.0
        gate = torch.sigmoid(self.gate(sig))  # [B,1]
        fused = self.norm(gate * tp + (1.0 - gate) * gp)
        return fused, gate


def build_fusion(kind: str, global_dim: int, tumor_dim: int, fusion_dim: int, **kw) -> nn.Module:
    if kind == "concat":
        return ConcatFusion(global_dim, tumor_dim, fusion_dim)
    if kind == "attention":
        return AttentionFusion(global_dim, tumor_dim, fusion_dim)
    if kind == "reliability":
        return ReliabilityFusion(global_dim, tumor_dim, fusion_dim, **kw)
    raise ValueError(f"Unknown fusion {kind!r}")
