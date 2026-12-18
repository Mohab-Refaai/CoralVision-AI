"""U-Net (Ronneberger et al., 2015) for binary segmentation, configurable depth and width.

Encoder: ``depth`` stages of [DoubleConv -> MaxPool 2x2].   Bottleneck: DoubleConv.
Decoder: ``depth`` stages of [ConvTranspose 2x2 (x2 upsample) -> concat skip -> DoubleConv].
Head:    1x1 conv -> 1 channel of raw logits (apply sigmoid only at inference).
DoubleConv = (3x3 conv, padding=1, no bias -> BatchNorm -> ReLU) x 2; padding=1 keeps H, W, so
skip connections concatenate without cropping. Input H and W must be divisible by 2**depth.
"""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Sequential):
    """Two 3x3 conv + BN + ReLU blocks (spatial size preserved by padding=1)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    """Learned x2 upsampling, concatenation with the encoder skip, then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch * 2, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([skip, self.up(x)], dim=1))


class UNet(nn.Module):
    """U-Net returning logits of shape (N, 1, H, W)."""

    def __init__(self, in_channels: int = 3, base_filters: int = 32, depth: int = 4) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = depth
        widths = [base_filters * 2 ** i for i in range(depth + 1)]
        self.encoders = nn.ModuleList()
        ch = in_channels
        for w in widths[:-1]:
            self.encoders.append(DoubleConv(ch, w))
            ch = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[-2], widths[-1])
        self.decoders = nn.ModuleList(Up(widths[i + 1], widths[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        div = 2 ** self.depth
        if x.shape[-2] % div or x.shape[-1] % div:
            raise ValueError(f"input H, W {tuple(x.shape[-2:])} must be divisible by {div}")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)
        return self.head(x)


def build_model(cfg: dict, pretrained: bool | None = None) -> nn.Module:
    """Construct the model named by ``model.arch`` ('unet' default, or 'resnet34_unet').

    ``pretrained`` overrides ``model.encoder_pretrained`` (use False when loading a checkpoint,
    so no ImageNet weights are downloaded at inference time).
    """
    m = cfg["model"]
    arch = m.get("arch", "unet")
    if arch == "unet":
        return UNet(m["in_channels"], m["base_filters"], m["depth"])
    if arch == "resnet34_unet":
        from src.models.resnet_unet import ResNet34UNet

        return ResNet34UNet(pretrained=m.get("encoder_pretrained", True) if pretrained is None else pretrained)
    raise ValueError(f"unknown model.arch {arch!r}")


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
