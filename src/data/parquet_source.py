"""Read CoralscapesV2 rows straight from the official parquet shards."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SPLITS = ("train", "validation", "test")


class Sample(NamedTuple):
    stem: str          # e.g. site23_000152_017682
    site: str          # e.g. site23
    image: np.ndarray  # HxWx3 uint8 RGB
    label: np.ndarray  # HxW uint8 fine class ids (0 = unlabeled)


def shard_paths(root: Path, split: str) -> list[Path]:
    """Sorted parquet shards of one split; raises if none exist."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    files = sorted((Path(root) / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet shards for {split} under {root}/data (see docs/DATASET_SETUP.md)")
    return files


def iter_split(root: Path, split: str, decode_label: bool = True) -> Iterator[Sample]:
    """Yield decoded samples of a split in the stable shard/row order."""
    for path in shard_paths(root, split):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["image", "label"])
            for im, lb in zip(tbl["image"].to_pylist(), tbl["label"].to_pylist()):
                stem = im["path"].removesuffix("_leftImg8bit.png")
                image = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
                label = np.asarray(Image.open(io.BytesIO(lb["bytes"]))) if decode_label else np.empty(0, np.uint8)
                yield Sample(stem, stem.split("_")[0], image, label)


def load_stems(root: Path, split: str, stems: set[str]) -> dict[str, Sample]:
    """Decode only the rows whose stem is in ``stems`` (image bytes of others are skipped)."""
    out: dict[str, Sample] = {}
    for path in shard_paths(root, split):
        tbl = pq.read_table(path, columns=["image", "label"])
        for im, lb in zip(tbl["image"].to_pylist(), tbl["label"].to_pylist()):
            stem = im["path"].removesuffix("_leftImg8bit.png")
            if stem in stems:
                out[stem] = Sample(stem, stem.split("_")[0],
                                   np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB")),
                                   np.asarray(Image.open(io.BytesIO(lb["bytes"]))))
    return out


def split_size(root: Path, split: str) -> int:
    """Number of rows in a split, from parquet metadata (no decoding)."""
    return sum(pq.ParquetFile(p).metadata.num_rows for p in shard_paths(root, split))
