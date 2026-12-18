"""Shared helpers: configuration, paths, seeding, logging, device selection."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config; ``dataset.root`` may be overridden by $CORALVISION_DATA_ROOT."""
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    env_root = os.environ.get("CORALVISION_DATA_ROOT")
    if env_root:
        cfg["dataset"]["root"] = env_root
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a timestamped format."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def get_device(prefer_gpu: bool = True) -> "torch.device":  # noqa: F821
    """CUDA when available (and preferred), otherwise CPU."""
    import torch

    return torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")
