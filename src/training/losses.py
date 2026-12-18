"""Losses for binary segmentation with an ignore mask (unlabeled pixels contribute nothing)."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MaskedBCEWithLogits(nn.Module):
    """BCEWithLogits averaged over labelled pixels only."""

    def __init__(self, ignore_index: int = 255) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.squeeze(1).float()
        valid = (target != self.ignore_index)
        t = (target == 1).float()
        loss = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        return (loss * valid).sum() / valid.sum().clamp_min(1)


class SoftDiceLoss(nn.Module):
    """1 - soft Dice of the coral class over labelled pixels, computed over the whole batch."""

    def __init__(self, ignore_index: int = 255, smooth: float = 1.0) -> None:
        super().__init__()
        self.ignore_index, self.smooth = ignore_index, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits.squeeze(1).float())
        valid = (target != self.ignore_index).float()
        t = (target == 1).float()
        p, t = p * valid, t * valid
        inter = (p * t).sum()
        return 1 - (2 * inter + self.smooth) / (p.sum() + t.sum() + self.smooth)


class BCEDiceLoss(nn.Module):
    """BCEWithLogits + dice_weight * soft Dice."""

    def __init__(self, ignore_index: int = 255, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.bce = MaskedBCEWithLogits(ignore_index)
        self.dice = SoftDiceLoss(ignore_index)
        self.w = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, target) + self.w * self.dice(logits, target)


def build_loss(name: str, ignore_index: int = 255, dice_weight: float = 1.0) -> nn.Module:
    """Factory: 'bce', 'bce_dice' or 'dice'."""
    if name == "bce":
        return MaskedBCEWithLogits(ignore_index)
    if name == "bce_dice":
        return BCEDiceLoss(ignore_index, dice_weight)
    if name == "dice":
        return SoftDiceLoss(ignore_index)
    raise ValueError(f"unknown loss {name!r}")
