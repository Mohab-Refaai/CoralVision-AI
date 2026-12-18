"""Deterministic preprocessing shared by training, evaluation and the app (no train/serve skew).

Image path:  original RGB -> cache size (INTER_AREA, anti-aliased downscale)
             -> network input size (bilinear) -> float32 -> (x - mean) / std, CHW.
Label path:  original ids -> cache size (nearest) -> [augment / input size (nearest)] -> binary LUT.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


def resize_image(img: np.ndarray, size_hw: Sequence[int]) -> np.ndarray:
    """Resize an HxWx3 uint8 image; INTER_AREA when shrinking, bilinear otherwise."""
    h, w = int(size_hw[0]), int(size_hw[1])
    shrinking = h < img.shape[0] or w < img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


def resize_label(lbl: np.ndarray, size_hw: Sequence[int]) -> np.ndarray:
    """Resize a label/id mask with nearest-neighbour (never invents ids)."""
    return cv2.resize(lbl, (int(size_hw[1]), int(size_hw[0])), interpolation=cv2.INTER_NEAREST)


def to_cache(img: np.ndarray, cache_hw: Sequence[int]) -> np.ndarray:
    """Original image -> cached resolution (step 1 of the image path)."""
    return resize_image(img, cache_hw)


def to_input(img: np.ndarray, input_hw: Sequence[int]) -> np.ndarray:
    """Cached-resolution image -> network input resolution with bilinear (step 2)."""
    return cv2.resize(img, (int(input_hw[1]), int(input_hw[0])), interpolation=cv2.INTER_LINEAR)


def normalize(img: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """uint8 HxWx3 -> float32 3xHxW standardised with the train-split statistics."""
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess_for_model(
    img: np.ndarray, cache_hw: Sequence[int], input_hw: Sequence[int],
    mean: Sequence[float], std: Sequence[float],
) -> np.ndarray:
    """Full inference image path, identical to the evaluation path of the dataset."""
    return normalize(to_input(to_cache(img, cache_hw), input_hw), mean, std)


def load_stats(path: str | Path) -> tuple[list[float], list[float]]:
    """Read the train-only channel mean/std written by scripts/prepare_data.py."""
    d = json.loads(Path(path).read_text())
    return d["mean"], d["std"]
