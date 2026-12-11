"""Reproducible image corruptions for robustness evaluation (eval-only).

Corruptions act on float tensors in [0,1] pixel space (B,3,H,W), i.e. BEFORE
ImageNet normalisation, so clean/corrupted are comparable. Every corruption
takes an explicit torch.Generator seed recorded by the caller.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _clamp(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, 1.0)


def gaussian_noise(x, severity: float, gen: torch.Generator):
    return _clamp(x + torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * severity)


def shot_noise(x, severity: float, gen: torch.Generator):
    lam = max(float(severity), 1.0)
    return _clamp(torch.poisson(x.clamp(0, 1) * lam, generator=gen).float() / lam)


def impulse_noise(x, severity: float, gen: torch.Generator):
    mask = torch.rand(x.shape, generator=gen, device=x.device) < severity
    vals = torch.randint(0, 2, x.shape, generator=gen, device=x.device).float()
    return torch.where(mask, vals, x)


def gaussian_blur(x, severity: float, gen: torch.Generator):
    sigma = float(severity)
    k = max(3, int(2 * round(3 * sigma) + 1))
    ax = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    kern = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    kern = (kern / kern.sum()).view(1, 1, 1, k)
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), kern.repeat(c, 1, 1, 1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), kern.transpose(2, 3).repeat(c, 1, 1, 1), groups=c)
    return _clamp(y)


def motion_blur(x, severity: float, gen: torch.Generator):
    length = max(3, int(severity))
    kern = torch.zeros(x.shape[1], 1, 1, length, device=x.device)
    kern[:, :, 0, :] = 1.0 / length
    return _clamp(F.conv2d(F.pad(x, (length // 2, length // 2, 0, 0), mode="reflect"), kern, groups=x.shape[1]))


def brightness(x, severity: float, gen: torch.Generator):
    return _clamp(x * float(severity))


def contrast(x, severity: float, gen: torch.Generator):
    mean = x.mean(dim=(2, 3), keepdim=True)
    return _clamp((x - mean) * float(severity) + mean)


def pixelate(x, severity: float, gen: torch.Generator):
    size = max(7, int(severity))
    small = F.interpolate(x, size=(size, size), mode="area")
    return _clamp(F.interpolate(small, size=x.shape[-2:], mode="nearest"))


def jpeg_like(x, severity: float, gen: torch.Generator):
    # Quantisation proxy for JPEG artefacts (no codec dependency in eval loop).
    levels = max(4, int(float(severity)))
    return _clamp(torch.round(x * levels) / levels)


def bias_field(x, severity: float, gen: torch.Generator):
    b, _, h, w = x.shape
    yy = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1)
    xx = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w)
    a = (torch.rand(b, 1, 1, 1, generator=gen, device=x.device) - 0.5) * float(severity)
    bb = (torch.rand(b, 1, 1, 1, generator=gen, device=x.device) - 0.5) * float(severity)
    field = 1.0 + a * xx + bb * yy + a * bb * xx * yy * 0.5
    return _clamp(x * field)


CORRUPTIONS = {
    "gaussian_noise": (gaussian_noise, [0.05, 0.10, 0.20]),
    "shot_noise": (shot_noise, [200.0, 100.0, 50.0]),
    "impulse_noise": (impulse_noise, [0.03, 0.07, 0.12]),
    "gaussian_blur": (gaussian_blur, [1.0, 2.0, 3.0]),
    "motion_blur": (motion_blur, [3.0, 5.0, 9.0]),
    "brightness": (brightness, [0.7, 0.5, 0.3]),
    "contrast": (contrast, [0.7, 0.5, 0.3]),
    "pixelate": (pixelate, [112.0, 56.0, 28.0]),
    "jpeg_like": (jpeg_like, [12.0, 8.0, 5.0]),
    "bias_field": (bias_field, [0.4, 0.7, 1.0]),
}


def apply_corruption(name: str, x01: torch.Tensor, severity_idx: int, seed: int = 0) -> torch.Tensor:
    """Apply corruption `name` at severity index 0/1/2 to [0,1] tensor x01."""
    fn, levels = CORRUPTIONS[name]
    gen = torch.Generator(device=x01.device)
    gen.manual_seed(int(seed))
    return fn(x01, levels[severity_idx], gen)


def corruption_grid() -> list[dict]:
    grid = []
    for name, (_, levels) in CORRUPTIONS.items():
        for i, lev in enumerate(levels):
            grid.append({"corruption": name, "severity": i + 1, "level": lev})
    return grid
