"""Evaluate any predictor on an official split at ORIGINAL resolution with the shared metric code."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.data.class_mapping import build_binary_lut
from src.data.parquet_source import iter_split
from src.evaluation.metrics import Confusion, check_dice_iou_identity, confusion, metrics_from_confusion

log = logging.getLogger(__name__)
Predictor = Callable[[np.ndarray], np.ndarray]  # RGB HxWx3 uint8 -> {0,1} HxW uint8


def evaluate_split(predict: Predictor, data_root: Path, split: str, cfg: dict[str, Any],
                   keep_stems: set[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    """Per-image confusion/metrics and coverage for every image of ``split``.

    Returns {"per_image": [...], "total": Confusion, "kept": {stem: (image, gt, pred)}}.
    ``kept`` holds full-resolution arrays only for ``keep_stems`` (figures).
    """
    bt = cfg["binary_task"]
    ign = bt["ignore_index"]
    lut = build_binary_lut(bt["coral_states"], unlabeled_policy=bt["unlabeled_policy"], ignore_index=ign)
    per_image, total, kept = [], Confusion(0, 0, 0, 0), {}
    t0 = time.time()
    for i, s in enumerate(iter_split(data_root, split)):
        if limit is not None and i >= limit:
            break
        gt = lut[s.label]
        t1 = time.perf_counter()
        pred = predict(s.image)
        dt = (time.perf_counter() - t1) * 1000
        if pred.shape != gt.shape:
            raise ValueError(f"{s.stem}: prediction {pred.shape} != label {gt.shape}")
        c = confusion(pred, gt, ign)
        m = metrics_from_confusion(c)
        if not check_dice_iou_identity(m):
            raise AssertionError(f"{s.stem}: Dice/IoU identity violated {m}")
        valid = gt != ign
        per_image.append({"stem": s.stem, "site": s.site, **c.as_dict(), **m,
                          "gt_coverage": float((gt == 1).sum() / valid.sum()) if valid.any() else 0.0,
                          "pred_coverage_labelled": float(pred[valid].mean()) if valid.any() else 0.0,
                          "pred_coverage_all": float(pred.mean()),
                          "latency_ms": dt})
        total = total + c
        if keep_stems and s.stem in keep_stems:
            kept[s.stem] = (s.image, gt, pred)
        if (i + 1) % 100 == 0:
            log.info("%s: %d images (%.0fs)", split, i + 1, time.time() - t0)
    return {"per_image": per_image, "total": total, "kept": kept}
