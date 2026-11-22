"""Encoder-decoder network producing line and keypoint heatmaps.

- Encoder: an ImageNet-pretrained ResNet (torchvision).
- Context: a small transformer over the stride-32 features. Telling a
  penalty area's top edge from a goal area's, or the left end from the
  right, depends on the whole frame, which convolutions alone see poorly.
- Decoder: U-Net style, joining encoder features back up to stride 2.
- Head: one logit map per line class followed by one per keypoint class.

Any input size works; decoder stages resample to their skip connection's
size, so heights such as 360 that are not multiples of 32 are fine.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

BACKBONES = ("resnet18", "resnet34", "resnet50")
#: Initial output bias, so the first predictions are near the heatmaps'
#: mostly-empty prior instead of 0.5 everywhere.
_PRIOR_BIAS = -4.0


def _conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int, convs: int = 2) -> None:
        super().__init__()
        layers = [_conv(cin + cskip, cout)] + [_conv(cout, cout) for _ in range(convs - 1)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


def _sine_positions(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """2-D sine/cosine position encoding, ``(h * w, dim)``."""
    quarter = dim // 4
    freq = torch.exp(torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / quarter))
    ys = torch.linspace(0, 1, h, device=device)[:, None] * freq * 2 * math.pi
    xs = torch.linspace(0, 1, w, device=device)[:, None] * freq * 2 * math.pi
    y = torch.cat([ys.sin(), ys.cos()], dim=1)[:, None, :].expand(h, w, 2 * quarter)
    x = torch.cat([xs.sin(), xs.cos()], dim=1)[None, :, :].expand(h, w, 2 * quarter)
    return torch.cat([y, x], dim=2).reshape(h * w, 4 * quarter).to(dtype)


class SemanticMarkingNet(nn.Module):
    def __init__(self, n_lines: int, n_keypoints: int, backbone: str = "resnet34",
                 pretrained: bool = True, context_layers: int = 2, context_dim: int = 256) -> None:
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone {backbone!r}; choose from {BACKBONES}")
        weights = "DEFAULT" if pretrained else None
        net = getattr(models, backbone)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # stride 2
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])  # strides 4..32
        widths = [64, 64, 128, 256, 512] if backbone in ("resnet18", "resnet34") else [64, 256, 512, 1024, 2048]

        self.project = nn.Sequential(nn.Conv2d(widths[4], context_dim, 1, bias=False),
                                     nn.BatchNorm2d(context_dim), nn.ReLU(inplace=True))
        layer = nn.TransformerEncoderLayer(context_dim, nhead=8, dim_feedforward=2 * context_dim,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, context_layers, enable_nested_tensor=False) if context_layers else None

        self.up16 = _Up(context_dim, widths[3], 192)
        self.up8 = _Up(192, widths[2], 128)
        self.up4 = _Up(128, widths[1], 96)
        self.skip2 = nn.Sequential(nn.Conv2d(widths[0], 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.up2 = _Up(96, 32, 48, convs=1)
        self.head = nn.Conv2d(48, n_lines + n_keypoints, 1)
        nn.init.constant_(self.head.bias, _PRIOR_BIAS)
        self.n_lines, self.n_keypoints = n_lines, n_keypoints

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(b, lines + keypoints, ceil(h/2), ceil(w/2))``."""
        s2 = self.stem(x)
        s4 = self.layers[0](self.pool(s2))
        s8 = self.layers[1](s4)
        s16 = self.layers[2](s8)
        s32 = self.project(self.layers[3](s16))
        if self.context is not None:
            b, c, h, w = s32.shape
            tokens = s32.flatten(2).transpose(1, 2)
            tokens = tokens + _sine_positions(h, w, c, tokens.device, tokens.dtype)
            s32 = self.context(tokens).transpose(1, 2).reshape(b, c, h, w)
        y = self.up16(s32, s16)
        y = self.up8(y, s8)
        y = self.up4(y, s4)
        y = self.up2(y, self.skip2(s2))
        return self.head(y)


#: ImageNet normalisation, applied to RGB input scaled to [0, 1].
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalise(images: torch.Tensor) -> torch.Tensor:
    """uint8 ``(b, 3, h, w)`` RGB -> normalised float."""
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255.0 - mean) / std
