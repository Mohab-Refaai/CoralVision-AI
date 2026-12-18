"""Phase 4: classical (non-learned) baseline - per-image Otsu threshold on one colour feature.

The only "fitting" is choosing the colour feature and polarity, done on the VALIDATION split
(never test). Otsu then picks a threshold independently for every image.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

FEATURES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "gray": lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
    "lab_a": lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1],
    "lab_b": lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 2],
    "hsv_s": lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1],
    "hsv_v": lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2],
    "red": lambda rgb: rgb[..., 0],
    "red_minus_blue": lambda rgb: np.clip(rgb[..., 0].astype(np.int16) - rgb[..., 2] + 128, 0, 255).astype(np.uint8),
}


def otsu_segment(rgb: np.ndarray, feature: str, invert: bool, blur: int = 5) -> np.ndarray:
    """Binary coral prediction (uint8 {0,1}) for one RGB image."""
    f = FEATURES[feature](rgb)
    if blur:
        f = cv2.GaussianBlur(f, (blur, blur), 0)
    _, th = cv2.threshold(f, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (1 - th if invert else th).astype(np.uint8)


class OtsuBaseline:
    """Callable predictor: original RGB -> binary mask of the same size.

    Works at ``work_hw`` resolution (same anti-aliased downscale as the U-Net cache) and
    upsamples the mask back with nearest-neighbour, mirroring the U-Net evaluation path.
    """

    def __init__(self, feature: str, invert: bool, work_hw: tuple[int, int] = (512, 1024)) -> None:
        self.feature, self.invert, self.work_hw = feature, invert, work_hw

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (self.work_hw[1], self.work_hw[0]), interpolation=cv2.INTER_AREA)
        m = otsu_segment(small, self.feature, self.invert)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
