"""Phase 3: decode the official splits once and cache them at the configured cache size.

Writes data/processed/<split>/<stem>.npz (image uint8 HxWx3, label uint8 HxW fine ids),
data/processed/index.csv (split, stem, site, per-image statistics at original resolution) and
data/processed/stats.json (channel mean/std computed on TRAIN ONLY, to avoid leakage).

    python scripts/prepare_data.py            # idempotent: skips cached files
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.class_mapping import build_binary_lut  # noqa: E402
from src.data.parquet_source import SPLITS, iter_split, split_size  # noqa: E402
from src.data.preprocessing import resize_label, to_cache  # noqa: E402
from src.utils import load_config, resolve, setup_logging  # noqa: E402

log = logging.getLogger("prepare_data")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="re-encode even if cached")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    root = resolve(cfg["dataset"]["root"])
    out = resolve(cfg["preprocess"]["processed_root"])
    cache_hw = cfg["preprocess"]["cache_size"]
    bt = cfg["binary_task"]
    lut = build_binary_lut(bt["coral_states"], unlabeled_policy=bt["unlabeled_policy"], ignore_index=bt["ignore_index"])
    ign = bt["ignore_index"]

    rows: list[dict] = []
    ch_sum = np.zeros(3, np.float64)
    ch_sq = np.zeros(3, np.float64)
    n_px = 0
    for split in SPLITS:
        (out / split).mkdir(parents=True, exist_ok=True)
        n, t0 = split_size(root, split), time.time()
        for i, s in enumerate(iter_split(root, split)):
            f = out / split / f"{s.stem}.npz"
            img_c = to_cache(s.image, cache_hw)
            if args.force or not f.exists():
                np.savez(f, image=img_c, label=resize_label(s.label, cache_hw))
            b = lut[s.label]
            labelled = int((b != ign).sum())
            coral = int((b == 1).sum())
            rows.append({
                "split": split, "stem": s.stem, "site": s.site,
                "orig_h": s.image.shape[0], "orig_w": s.image.shape[1],
                "label_h": s.label.shape[0], "label_w": s.label.shape[1],
                "unlabeled_frac": round(1 - labelled / b.size, 6),
                "coral_frac_of_labelled": round(coral / labelled, 6) if labelled else "",
                "coral_frac_of_all": round(coral / b.size, 6),
                "n_classes_present": int(len(np.unique(s.label[s.label > 0]))),
            })
            if split == "train":  # statistics from TRAIN ONLY
                x = img_c.reshape(-1, 3).astype(np.float64) / 255.0
                ch_sum += x.sum(0)
                ch_sq += (x ** 2).sum(0)
                n_px += x.shape[0]
            if (i + 1) % 200 == 0 or i + 1 == n:
                log.info("%s %d/%d (%.0fs)", split, i + 1, n, time.time() - t0)

    mean = ch_sum / n_px
    std = np.sqrt(ch_sq / n_px - mean ** 2)
    stats = {"mean": mean.round(6).tolist(), "std": std.round(6).tolist(),
             "computed_on": "train", "n_images": sum(r["split"] == "train" for r in rows),
             "resolution": cache_hw}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("cached %d samples -> %s; train mean=%s std=%s", len(rows), out, stats["mean"], stats["std"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
