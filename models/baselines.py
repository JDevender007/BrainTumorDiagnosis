"""Classification-only backbone baselines with the same dict contract as the multitask model."""
from __future__ import annotations

import torch
import torch.nn as nn

from models.encoders import BackboneEncoder
from models.heads import ClsHead


class ViTClassifier(nn.Module):
    """ViT-B/16 classification-only baseline (torchvision). Same dict contract.

    Implementation added in Master Completion; NO trained checkpoint exists —
    never claim it was evaluated without training evidence. Pretrained weights
    only if caller passes pretrained=True (provenance: torchvision ImageNet).
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = False, dropout: float = 0.0):
        super().__init__()
        from torchvision.models import vit_b_16
        m = vit_b_16(weights=None)
        if pretrained:
            from torchvision.models import ViT_B_16_Weights
            m = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        m.heads = nn.Sequential(nn.Linear(m.heads.head.in_features, num_classes)) if dropout == 0 else \
            nn.Sequential(nn.Dropout(dropout), nn.Linear(m.heads.head.in_features, num_classes))
        self.model = m

    def forward(self, x: torch.Tensor) -> dict:
        logits = self.model(x)
        return {"logits": logits, "probabilities": torch.softmax(logits.float(), dim=1),
                "seg_logits": None, "fg_prob": None, "fused_features": None}


class BackboneClassifier(nn.Module):
    """Encoder pooled features -> MLP head. Returns the multitask dict contract (no seg)."""

    def __init__(self, backbone: str = "densenet121", pretrained: bool = True, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.encoder = BackboneEncoder(backbone, pretrained=pretrained)
        self.head = ClsHead(self.encoder.out_channels, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict:
        enc = self.encoder(x)
        logits = self.head(enc.pooled)
        return {
            "logits": logits,
            "probabilities": torch.softmax(logits.float(), dim=1),
            "seg_logits": None,
            "fg_prob": None,
            "fused_features": enc.pooled,
        }
