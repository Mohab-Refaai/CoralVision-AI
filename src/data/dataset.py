"""PyTorch dataset over the cached official splits with synchronized image/mask augmentation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.class_mapping import build_binary_lut
from src.data.preprocessing import normalize, to_input


def build_train_transform(cfg: dict[str, Any]) -> A.Compose:
    """Geometric + photometric augmentations applied identically to image and mask.

    Geometric ops use nearest-neighbour for the mask; pixels rotated in from outside the
    image get ``ignore_index`` so they never count as background.
    """
    a, p = cfg["augment"], cfg["preprocess"]
    ign = cfg["binary_task"]["ignore_index"]
    cj = a["color_jitter"]
    h, w = p["input_size"]
    return A.Compose([
        A.RandomResizedCrop(size=(h, w), scale=tuple(a["crop_scale"]), ratio=tuple(a["crop_ratio"]),
                            interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST, p=1.0),
        A.HorizontalFlip(p=a["hflip_p"]),
        A.VerticalFlip(p=a["vflip_p"]),
        A.Rotate(limit=a["rotate_limit"], interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=ign, p=a["rotate_p"]),
        A.RandomBrightnessContrast(brightness_limit=a["brightness_contrast"],
                                   contrast_limit=a["brightness_contrast"], p=a["brightness_contrast_p"]),
        A.ColorJitter(brightness=cj["brightness"], contrast=cj["contrast"], saturation=cj["saturation"],
                      hue=cj["hue"], p=cj["p"]),
    ])


def worker_init_fn(worker_id: int) -> None:
    """Seed numpy / random / albumentations per DataLoader worker from torch's worker seed."""
    import random

    from torch.utils.data import get_worker_info

    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)
    info = get_worker_info()
    tf = getattr(info.dataset, "tf", None) if info else None
    if tf is not None and hasattr(tf, "set_random_seed"):
        tf.set_random_seed(s)


class CoralDataset(Dataset):
    """Binary coral segmentation samples from ``data/processed/<split>/*.npz``.

    Returns (image float32 3xHxW normalised, mask int64 HxW in {0, 1, ignore_index}, stem).
    """

    def __init__(self, cfg: dict[str, Any], split: str, processed_root: Path, train: bool = False,
                 limit: int | None = None, norm: tuple[list[float], list[float]] | None = None) -> None:
        self.cfg, self.split, self.train = cfg, split, train
        self.dir = Path(processed_root) / split
        with open(Path(processed_root) / "index.csv", newline="") as fh:
            stems = [r["stem"] for r in csv.DictReader(fh) if r["split"] == split]
        if not stems:
            raise FileNotFoundError(f"no cached samples for {split}; run scripts/prepare_data.py")
        self.stems = stems[:limit] if limit else stems
        import json
        stats = json.loads((Path(processed_root) / "stats.json").read_text())
        # train-split statistics by default; a pre-trained encoder passes its own (ImageNet) stats
        self.mean, self.std = norm if norm is not None else (stats["mean"], stats["std"])
        bt = cfg["binary_task"]
        self.lut = build_binary_lut(bt["coral_states"], unlabeled_policy=bt["unlabeled_policy"],
                                    ignore_index=bt["ignore_index"])
        self.input_hw = cfg["preprocess"]["input_size"]
        self.tf = build_train_transform(cfg) if train else None

    def __len__(self) -> int:
        return len(self.stems)

    def load_cached(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Cached image (uint8) and binary mask at cache resolution."""
        with np.load(self.dir / f"{self.stems[idx]}.npz") as z:
            return z["image"], self.lut[z["label"]]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img, mask = self.load_cached(idx)
        if self.tf is not None:
            out = self.tf(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        else:
            img = to_input(img, self.input_hw)
            mask = cv2.resize(mask, (self.input_hw[1], self.input_hw[0]), interpolation=cv2.INTER_NEAREST)
        x = normalize(img, self.mean, self.std)
        return torch.from_numpy(x), torch.from_numpy(mask.astype(np.int64)), self.stems[idx]
