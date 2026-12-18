"""U-Net with a ResNet34 encoder (optionally ImageNet pre-trained).

Encoder (torchvision ResNet34) feature maps used as skips, for input H x W:
    stem  conv7x7/2 + BN + ReLU   ->  64 ch, H/2
    layer1 (after maxpool /2)     ->  64 ch, H/4
    layer2                        -> 128 ch, H/8
    layer3                        -> 256 ch, H/16
    layer4 (bottleneck)           -> 512 ch, H/32
Decoder: 5 x [ConvTranspose 2x2 (x2) -> concat skip (if any) -> DoubleConv], channels
256, 128, 64, 32, 16, then 1x1 conv -> 1 logit. Same block design as the standard U-Net decoder.
Input H and W must be divisible by 32.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

from src.models.unet import DoubleConv

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class UpBlock(nn.Module):
    """x2 learned upsampling, optional skip concatenation, DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """U-Net decoder on a ResNet34 encoder; returns logits (N, 1, H, W)."""

    def __init__(self, pretrained: bool = True, decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16)) -> None:
        super().__init__()
        enc = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)          # 64, H/2
        self.pool = enc.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        skips = (256, 128, 64, 64, 0)    # layer3, layer2, layer1, stem, none
        ins = (512,) + tuple(decoder_channels[:-1])
        self.decoders = nn.ModuleList(UpBlock(i, s, o) for i, s, o in zip(ins, skips, decoder_channels))
        self.head = nn.Conv2d(decoder_channels[-1], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError(f"input H, W {tuple(x.shape[-2:])} must be divisible by 32")
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.layer4(s3)
        for dec, skip in zip(self.decoders, (s3, s2, s1, s0, None)):
            x = dec(x, skip)
        return self.head(x)
