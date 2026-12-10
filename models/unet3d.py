"""Standalone 3D U-Net for BraTS (separate pipeline from the 2D multitask model)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout), nn.LeakyReLU(0.01, inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DecoderBlock3D(nn.Module):
    def __init__(self, cin: int, skip_ch: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2)
        self.conv = ConvBlock3D(cout + skip_ch, cout, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet3D(nn.Module):
    """Input [B,4,D,H,W] (t1n,t1c,t2w,t2f) -> logits [B,num_classes,D,H,W]."""

    def __init__(self, in_channels: int = 4, num_classes: int = 5, base_channels: int = 16, dropout: float = 0.1):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = ConvBlock3D(in_channels, c1, dropout)
        self.enc2 = ConvBlock3D(c1, c2, dropout)
        self.enc3 = ConvBlock3D(c2, c3, dropout)
        self.bottleneck = ConvBlock3D(c3, c4, dropout)
        self.pool = nn.MaxPool3d(2)
        self.dec3 = DecoderBlock3D(c4, c3, c3, dropout)
        self.dec2 = DecoderBlock3D(c3, c2, c2, dropout)
        self.dec1 = DecoderBlock3D(c2, c1, c1, dropout)
        self.out = nn.Conv3d(c1, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(b, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.out(d1)
