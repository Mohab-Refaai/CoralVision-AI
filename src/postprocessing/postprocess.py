"""Post-processing of the coral probability map and coverage statistics.

Coverage is reported in PIXELS and PERCENT of the image only. No physical area (cm^2 / m^2)
is computed, because the images carry no scale calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class CoverageStats:
    coral_pixels: int
    total_pixels: int
    coverage_pct: float      # coral / total * 100
    background_pct: float    # 100 - coverage_pct
    n_regions: int           # 8-connected components of the final mask
    largest_region_px: int

    def as_dict(self) -> dict:
        return asdict(self)


def binarize(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Probability map -> uint8 {0,1}."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    return (prob >= threshold).astype(np.uint8)


def morphology(mask: np.ndarray, op: str = "none", kernel_size: int = 5) -> np.ndarray:
    """Optional opening (removes specks) and/or closing (fills small holes)."""
    if op == "none" or kernel_size <= 1:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if op in ("open", "open_close"):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if op in ("close", "open_close"):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    if op not in ("open", "close", "open_close"):
        raise ValueError(f"unknown morphology op {op!r}")
    return mask


def remove_small_regions(mask: np.ndarray, min_region_px: int) -> np.ndarray:
    """Drop 8-connected components smaller than ``min_region_px``."""
    if min_region_px <= 0:
        return mask
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_region_px
    return keep[lab]


def coverage_stats(mask: np.ndarray) -> CoverageStats:
    """Pixel counts, coverage %, connected regions and the largest region of a {0,1} mask."""
    total = int(mask.size)
    coral = int(mask.sum())
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    cov = 100.0 * coral / total if total else 0.0
    return CoverageStats(coral, total, cov, 100.0 - cov, int(n - 1), int(areas.max()))


def postprocess(prob: np.ndarray, threshold: float = 0.5, op: str = "none", kernel_size: int = 5,
                min_region_px: int = 0) -> tuple[np.ndarray, CoverageStats]:
    """threshold -> morphology -> small-region removal -> statistics."""
    m = binarize(prob, threshold)
    m = morphology(m, op, kernel_size)
    m = remove_small_regions(m, min_region_px)
    return m, coverage_stats(m)
