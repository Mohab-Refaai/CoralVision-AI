"""Phase 4: select the Otsu feature/polarity on VALIDATION, then evaluate once on TEST.

    python scripts/run_baseline.py
Outputs: reports/baseline/{selection.json, test_per_image.csv, test_summary.json}
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline.classical import FEATURES, OtsuBaseline, otsu_segment  # noqa: E402
from src.data.dataset import CoralDataset  # noqa: E402
from src.evaluation.metrics import confusion, metrics_from_confusion, summarize  # noqa: E402
from src.evaluation.runner import evaluate_split  # noqa: E402
from src.utils import load_config, resolve, setup_logging  # noqa: E402

log = logging.getLogger("baseline")


def main() -> int:
    setup_logging()
    cfg = load_config()
    out = resolve("reports/baseline")
    out.mkdir(parents=True, exist_ok=True)
    proc = resolve(cfg["preprocess"]["processed_root"])
    ign = cfg["binary_task"]["ignore_index"]

    # 1) selection on validation (cached 512x1024 images, per-image mean IoU)
    val = CoralDataset(cfg, "validation", proc, train=False)
    cached = [val.load_cached(i) for i in range(len(val))]
    scores = {}
    for feat in FEATURES:
        for inv in (False, True):
            ious = [metrics_from_confusion(confusion(otsu_segment(img, feat, inv), m, ign))["iou"] for img, m in cached]
            scores[f"{feat}|{'inv' if inv else 'pos'}"] = float(np.mean(ious))
    best = max(scores, key=scores.get)
    feat, pol = best.split("|")
    log.info("validation mean IoU per option: %s", json.dumps(scores, indent=1))
    log.info("selected %s (val IoU %.4f)", best, scores[best])
    (out / "selection.json").write_text(json.dumps({"val_mean_iou": scores, "selected": best}, indent=2))

    # 2) single evaluation on test at original resolution
    res = evaluate_split(OtsuBaseline(feat, pol == "inv", tuple(cfg["preprocess"]["cache_size"])),
                         resolve(cfg["dataset"]["root"]), "test", cfg)
    rows = res["per_image"]
    with open(out / "test_per_image.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"method": f"Otsu on {feat} ({pol})", "n_images": len(rows),
               "per_image_mean": summarize(rows), "pooled_confusion": res["total"].as_dict(),
               "pooled_metrics": metrics_from_confusion(res["total"])}
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("test per-image mean: %s", {k: round(v["mean"], 4) for k, v in summary["per_image_mean"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
