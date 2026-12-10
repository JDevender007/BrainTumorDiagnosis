"""Reusable 2D encoders returning an explicit feature map (no forward hooks).

Each encoder returns (deepest_feature_map [B,C,H,W], pooled [B,C], skips)
where `skips` is a list of intermediate maps ordered shallow->deep (may be
empty for backbones whose internal stages we do not tap).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


@dataclass
class EncoderOutput:
    feature_map: torch.Tensor
    pooled: torch.Tensor
    skips: list[torch.Tensor]


class BackboneEncoder(nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.name = name
        weights = None
        if pretrained:
            wmap = {
                "densenet121": models.DenseNet121_Weights.DEFAULT,
                "resnet50": models.ResNet50_Weights.DEFAULT,
                "efficientnet_v2_s": models.EfficientNet_V2_S_Weights.DEFAULT,
                "convnext_tiny": models.ConvNeXt_Tiny_Weights.DEFAULT,
                "swin_t": models.Swin_T_Weights.DEFAULT,
            }
            weights = wmap.get(name)
        if name == "densenet121":
            m = models.densenet121(weights=weights)
            self.body = m.features
        elif name == "resnet50":
            m = models.resnet50(weights=weights)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
            self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4
            self.body = None
        elif name == "efficientnet_v2_s":
            self.body = models.efficientnet_v2_s(weights=weights).features
        elif name == "convnext_tiny":
            self.body = models.convnext_tiny(weights=weights).features
        elif name == "swin_t":
            self.body = models.swin_t(weights=weights).features
        else:
            raise ValueError(f"Unsupported encoder {name!r}; choose densenet121/resnet50/efficientnet_v2_s/convnext_tiny/swin_t")
        was_training = self.training
        self.eval()
        with torch.no_grad():
            out = self.forward(torch.zeros(1, 3, 224, 224))
        self.train(was_training)
        self.out_channels = out.feature_map.shape[1]
        self.skip_channels = [s.shape[1] for s in out.skips]

    def forward(self, x: torch.Tensor) -> EncoderOutput:
        if self.name == "densenet121":
            feats = self.body
            skips: list[torch.Tensor] = []
            h = x
            for i, layer in enumerate(feats):
                h = layer(h)
                if i in (3, 5, 7, 9):  # pool0, transition1, transition2, transition3 taps (shallow->deep)
                    skips.append(h)
            fmap = h
        elif self.name == "resnet50":
            h = self.stem(x)
            s1 = self.layer1(h)
            s2 = self.layer2(s1)
            s3 = self.layer3(s2)
            fmap = self.layer4(s3)
            skips = [s1, s2, s3]
        elif self.name == "swin_t":
            fmap_nhwc = self.body(x)  # [B,H,W,C]
            fmap = fmap_nhwc.permute(0, 3, 1, 2).contiguous()
            skips = []
        else:  # efficientnet_v2_s, convnext_tiny: features output
            fmap = self.body(x)
            if fmap.dim() == 2:  # defensive: pooled already
                fmap = fmap.view(fmap.shape[0], fmap.shape[1], 1, 1)
            elif fmap.dim() == 4 and self.name == "convnext_tiny" and fmap.shape[1] < fmap.shape[2]:
                fmap = fmap.permute(0, 3, 1, 2).contiguous()
            skips = []
        pooled = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        return EncoderOutput(feature_map=fmap, pooled=pooled, skips=skips)
