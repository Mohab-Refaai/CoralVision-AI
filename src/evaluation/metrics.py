"""Binary segmentation metrics computed per image (ignore pixels excluded), then averaged.

Conventions for empty cases (no coral in ground truth AND none predicted): IoU = Dice = 1,
precision = recall = 1 (perfect agreement on "no coral"). Specificity with no negatives = 1.
These conventions are applied identically to every method compared.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch


@dataclass
class Confusion:
    tp: int
    fp: int
    fn: int
    tn: int

    def __add__(self, o: "Confusion") -> "Confusion":
        return Confusion(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn, self.tn + o.tn)

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def confusion(pred: np.ndarray | torch.Tensor, target: np.ndarray | torch.Tensor, ignore_index: int = 255) -> Confusion:
    """Confusion counts for one image; ``pred`` in {0,1}, ``target`` in {0,1,ignore_index}."""
    if isinstance(pred, torch.Tensor):
        pred, target = pred.detach().cpu().numpy(), target.detach().cpu().numpy()
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    valid = target != ignore_index
    p = pred.astype(bool) & valid
    t = (target == 1) & valid
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t & valid).sum())
    tn = int(valid.sum()) - tp - fp - fn
    return Confusion(tp, fp, fn, tn)


def _ratio(num: int, den: int, empty: float = 1.0) -> float:
    return num / den if den else empty


def metrics_from_confusion(c: Confusion) -> dict[str, float]:
    """Accuracy, precision, recall, specificity, IoU, Dice from confusion counts."""
    total = c.tp + c.fp + c.fn + c.tn
    return {
        "accuracy": _ratio(c.tp + c.tn, total),
        "precision": _ratio(c.tp, c.tp + c.fp),
        "recall": _ratio(c.tp, c.tp + c.fn),
        "specificity": _ratio(c.tn, c.tn + c.fp),
        "iou": _ratio(c.tp, c.tp + c.fp + c.fn),
        "dice": _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn),
    }


METRIC_NAMES = ("accuracy", "precision", "recall", "specificity", "iou", "dice")


def summarize(per_image: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean, std and median of each per-image metric."""
    out = {}
    for k in METRIC_NAMES:
        v = np.array([m[k] for m in per_image], dtype=np.float64)
        out[k] = {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v))}
    return out


def check_dice_iou_identity(m: dict[str, float], tol: float = 1e-9) -> bool:
    """Per image: Dice = 2 IoU / (1 + IoU) and Dice >= IoU."""
    iou, dice = m["iou"], m["dice"]
    return abs(dice - 2 * iou / (1 + iou)) <= tol and dice + tol >= iou


@torch.no_grad()
def batch_confusions(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5,
                     ignore_index: int = 255) -> list[Confusion]:
    """Per-image confusions for a batch of logits (N,1,H,W) and targets (N,H,W), on device."""
    pred = torch.sigmoid(logits.float()).squeeze(1) >= threshold
    valid = target != ignore_index
    t = (target == 1) & valid
    p = pred & valid
    tp = (p & t).flatten(1).sum(1)
    fp = (p & ~t).flatten(1).sum(1)
    fn = (~pred & t).flatten(1).sum(1)
    tn = valid.flatten(1).sum(1) - tp - fp - fn
    return [Confusion(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(tp, fp, fn, tn)]
