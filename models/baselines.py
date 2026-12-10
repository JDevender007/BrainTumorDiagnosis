"""Classification-only backbone baselines with the same dict contract as the multitask model."""
from __future__ import annotations

import torch
import torch.nn as nn

from models.encoders import BackboneEncoder
from models.heads import ClsHead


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
