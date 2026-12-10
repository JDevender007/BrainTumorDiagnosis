"""Segmentation decoders, classification head, tumor pooling, quality signals."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SegDecoderUNet(nn.Module):
    """U-Net-style decoder over deepest map + skips (shallow->deep). Output: 1ch binary logits."""

    def __init__(self, deepest_channels: int, skip_channels: list[int], out_channels: int = 1, base: int = 64):
        super().__init__()
        self.skip_channels = skip_channels
        chs = [base * (2 ** i) for i in range(max(1, len(skip_channels)))]  # not used for sizing below
        # Decoder channels: start at deepest, halve per level up to base.
        self.blocks = nn.ModuleList()
        cin = deepest_channels
        for sc in reversed(skip_channels):
            cout = max(base, cin // 2)
            self.blocks.append(_conv_block(cin + sc, cout))
            cin = cout
        self.final_up = _conv_block(cin, base) if skip_channels else _conv_block(cin, base)
        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, deepest: torch.Tensor, skips: list[torch.Tensor], input_hw: tuple[int, int]) -> torch.Tensor:
        h = deepest
        for block, skip in zip(self.blocks, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], dim=1))
        h = F.interpolate(h, size=input_hw, mode="bilinear", align_corners=False)
        h = self.final_up(h)
        return self.head(h)


class SegDecoderLightweight(nn.Module):
    """No-skip decoder from the deepest map only (historical-style baseline decoder)."""

    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, out_channels, 1),
        )

    def forward(self, deepest: torch.Tensor, skips: list[torch.Tensor], input_hw: tuple[int, int]) -> torch.Tensor:
        out = self.net(deepest)
        if out.shape[-2:] != input_hw:
            out = F.interpolate(out, size=input_hw, mode="bilinear", align_corners=False)
        return out


def build_seg_decoder(kind: str, deepest_channels: int, skip_channels: list[int]) -> nn.Module:
    if kind == "unet" and len(skip_channels) > 0:
        return SegDecoderUNet(deepest_channels, skip_channels)
    return SegDecoderLightweight(deepest_channels)


class ClsHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.3, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TumorPool(nn.Module):
    """Probability-weighted pooling of the encoder map over the predicted tumor region."""

    def __init__(self, in_channels: int, out_dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_channels, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(inplace=True), nn.Dropout(0.2),
        )

    def forward(self, fmap: torch.Tensor, fg_prob: torch.Tensor) -> torch.Tensor:
        # fg_prob: [B,1,H,W] in [0,1]. Weighted average (area-independent).
        w = fg_prob.to(fmap.dtype)
        if w.shape[-2:] != fmap.shape[-2:]:
            w = F.interpolate(w, size=fmap.shape[-2:], mode="bilinear", align_corners=False)
        pooled = (fmap * w).sum(dim=(2, 3)) / (w.sum(dim=(1, 2, 3)).unsqueeze(1) + 1e-5)
        return self.fc(pooled)


class QualityEstimator(nn.Module):
    """Cheap, deterministic image-quality proxies from the input tensor itself.

    Signals (per sample): local contrast (std), sharpness (mean Sobel magnitude).
    Computed on the (normalised) input batch; used only as gate inputs.
    """

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_x.t().contiguous().view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1, keepdim=True)
        contrast = gray.std(dim=(1, 2, 3), unbiased=False).unsqueeze(1)
        gx = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), self.sobel_x)
        gy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), self.sobel_y)
        sharp = (gx.abs() + gy.abs()).mean(dim=(1, 2, 3)).unsqueeze(1)
        return torch.cat([contrast, sharp], dim=1)  # [B,2]
