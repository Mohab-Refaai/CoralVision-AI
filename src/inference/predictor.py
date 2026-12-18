"""Inference wrapper used by evaluation AND the app: exactly the training preprocessing.

original RGB -> to_cache (INTER_AREA) -> to_input (bilinear) -> normalise with train stats
-> U-Net logits -> sigmoid -> probability map resized (bilinear) back to the ORIGINAL size.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.data.preprocessing import preprocess_for_model
from src.models.unet import build_model
from src.postprocessing.postprocess import CoverageStats, postprocess


class CoralPredictor:
    """Loads a checkpoint once; ``predict_proba`` / ``segment`` work on any RGB image size."""

    def __init__(self, checkpoint: str | Path, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.cfg: dict[str, Any] = ck["config"]
        self.model = build_model(self.cfg, pretrained=False)   # weights come from the checkpoint
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.mean, self.std = ck["norm"]["mean"], ck["norm"]["std"]
        self.cache_hw = self.cfg["preprocess"]["cache_size"]
        self.input_hw = self.cfg["preprocess"]["input_size"]
        self.meta = {k: ck.get(k) for k in ("epoch", "val_iou", "meta")}
        # validation-tuned settings stored by scripts/evaluate.py (threshold, morphology, arch, reason)
        self.selection: dict = ck.get("selection") or {}

    @torch.no_grad()
    def predict_proba(self, rgb: np.ndarray) -> np.ndarray:
        """Coral probability map (float32, original HxW)."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"expected HxWx3 uint8 RGB, got {rgb.shape} {rgb.dtype}")
        x = torch.from_numpy(preprocess_for_model(rgb, self.cache_hw, self.input_hw, self.mean, self.std))
        logits = self.model(x.unsqueeze(0).to(self.device)).float()
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        return cv2.resize(prob, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    def segment(self, rgb: np.ndarray, threshold: float = 0.5, op: str = "none", kernel_size: int = 5,
                min_region_px: int = 0) -> tuple[np.ndarray, CoverageStats, float]:
        """Binary mask at original size, coverage statistics and inference time (ms)."""
        t0 = time.perf_counter()
        prob = self.predict_proba(rgb)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        mask, stats = postprocess(prob, threshold, op, kernel_size, min_region_px)
        return mask, stats, (time.perf_counter() - t0) * 1000
