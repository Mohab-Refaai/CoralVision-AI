"""Validate a local CoralscapesV2 snapshot and write a JSON + Markdown report.

Checks (all on the real files, nothing is assumed):
  * metadata: id2label.json has ids 1..95, label2color.json has the same names
  * split row counts match the expected official sizes
  * every image decodes as RGB PNG, every label as single-channel uint8 PNG of the same size
  * label values lie in {0..95}; image/label file names pair up (leftImg8bit <-> gtFine_labelIds)
  * no duplicate stems or byte-identical images across splits; dive-site overlap between splits
  * per-split pixel histogram over the 96 values, unlabeled share, coral share per coral-state group

Usage:
    python scripts/validate_dataset.py                    # full validation
    python scripts/validate_dataset.py --max-per-split 20 # quick smoke check
Dataset root: --root, else $CORALVISION_DATA_ROOT, else configs/config.yaml:dataset.root.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.class_mapping import STATE_GROUPS  # noqa: E402

log = logging.getLogger("validate_dataset")
SPLITS = ("train", "validation", "test")
STEM_RE = re.compile(r"^(?P<site>site\d+)_(?P<index>\d+)_(?P<frame>\d+)_leftImg8bit\.png$")


def resolve_root(cli_root: str | None, cfg: dict[str, Any]) -> Path:
    """Pick the dataset root from CLI, environment, or config (in that order)."""
    raw = cli_root or os.environ.get("CORALVISION_DATA_ROOT") or cfg["dataset"]["root"]
    root = Path(raw)
    return root if root.is_absolute() else PROJECT_ROOT / root


def check_metadata(root: Path) -> tuple[dict[int, str], list[str]]:
    """Validate id2label.json / label2color.json. Returns (id2label, errors)."""
    errors: list[str] = []
    id2label = {int(k): v for k, v in json.loads((root / "id2label.json").read_text()).items()}
    if sorted(id2label) != list(range(1, 96)):
        errors.append(f"id2label ids are not exactly 1..95 (got {len(id2label)} ids)")
    label2color = json.loads((root / "label2color.json").read_text())
    missing = set(id2label.values()) - set(label2color)
    if missing:
        errors.append(f"label2color is missing names: {sorted(missing)}")
    return id2label, errors


def validate(root: Path, expected: dict[str, int], max_per_split: int | None) -> dict[str, Any]:
    """Run every check and return the report dictionary."""
    id2label, errors = check_metadata(root)
    warnings: list[str] = []
    report: dict[str, Any] = {"root": str(root), "splits": {}, "errors": errors, "warnings": warnings}
    stems: dict[str, str] = {}
    hashes: dict[str, tuple[str, str, str]] = {}
    sites: dict[str, Counter] = defaultdict(Counter)
    sizes: Counter = Counter()

    for split in SPLITS:
        files = sorted((root / "data").glob(f"{split}-*.parquet"))
        if not files:
            errors.append(f"no parquet shards for split '{split}'")
            continue
        n_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        if n_rows != expected[split]:
            errors.append(f"{split}: {n_rows} rows, expected {expected[split]}")
        hist = np.zeros(256, dtype=np.int64)
        coral_frac: dict[str, list[float]] = {g: [] for g in STATE_GROUPS}
        unl_frac: list[float] = []
        n_seen, t0 = 0, time.time()
        for f in files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["image", "label"])
                for img_cell, lab_cell in zip(tbl["image"].to_pylist(), tbl["label"].to_pylist()):
                    if max_per_split is not None and n_seen >= max_per_split:
                        break
                    n_seen += 1
                    name = img_cell["path"]
                    m = STEM_RE.match(name or "")
                    if not m:
                        errors.append(f"{split}: unexpected image name {name!r}")
                        continue
                    stem = name.removesuffix("_leftImg8bit.png")
                    if lab_cell["path"] != f"{stem}_gtFine_labelIds.png":
                        errors.append(f"{split}: label {lab_cell['path']!r} does not pair with {name!r}")
                    if stem in stems:
                        errors.append(f"duplicate stem {stem} in {stems[stem]} and {split}")
                    stems[stem] = split
                    digest = hashlib.md5(img_cell["bytes"]).hexdigest()
                    label_digest = hashlib.md5(lab_cell["bytes"]).hexdigest()
                    if digest in hashes:
                        other_stem, other_split, other_label = hashes[digest]
                        same_label = "same" if other_label == label_digest else "different"
                        msg = (f"byte-identical image {stem} ({split}) == {other_stem} ({other_split}), "
                               f"{same_label} label file")
                        # Across splits this is leakage (error); within one split it is a duplicate (warning).
                        (errors if other_split != split else warnings).append(msg)
                    hashes[digest] = (stem, split, label_digest)
                    sites[split][m["site"]] += 1

                    img = Image.open(io.BytesIO(img_cell["bytes"]))
                    lab = Image.open(io.BytesIO(lab_cell["bytes"]))
                    if img.format != "PNG" or img.mode != "RGB":
                        errors.append(f"{stem}: image {img.format}/{img.mode}, expected PNG/RGB")
                    if lab.format != "PNG" or lab.mode != "L":
                        errors.append(f"{stem}: label {lab.format}/{lab.mode}, expected PNG/L")
                    if img.size != lab.size:
                        errors.append(f"{stem}: image size {img.size} != label size {lab.size}")
                    sizes[f"{img.size[0]}x{img.size[1]}"] += 1
                    arr = np.asarray(lab)
                    counts = np.bincount(arr.ravel(), minlength=256)
                    if counts[96:].any():
                        errors.append(f"{stem}: label values > 95 present")
                    hist += counts
                    total = arr.size
                    unl_frac.append(counts[0] / total)
                    for g, ids in STATE_GROUPS.items():
                        coral_frac[g].append(counts[list(ids)].sum() / total)
                if max_per_split is not None and n_seen >= max_per_split:
                    break
            if max_per_split is not None and n_seen >= max_per_split:
                break
        log.info("%s: %d/%d rows checked in %.1fs", split, n_seen, n_rows, time.time() - t0)
        total_px = int(hist.sum())
        report["splits"][split] = {
            "shards": [f.name for f in files],
            "rows_in_files": n_rows,
            "rows_checked": n_seen,
            "sites": dict(sorted(sites[split].items(), key=lambda kv: int(kv[0][4:]))),
            "pixel_share_by_class": {
                ("unlabeled" if i == 0 else id2label.get(i, f"id{i}")): round(int(hist[i]) / total_px, 6)
                for i in range(96) if hist[i]
            },
            "classes_present": int((hist[1:96] > 0).sum()),
            "unlabeled_pixel_share": round(int(hist[0]) / total_px, 6),
            "coral_pixel_share_by_state": {
                g: round(int(hist[list(ids)].sum()) / total_px, 6) for g, ids in STATE_GROUPS.items()
            },
            "per_image_mean_coral_share_by_state": {g: round(float(np.mean(v)), 6) for g, v in coral_frac.items()},
            "per_image_unlabeled_share": {
                "mean": round(float(np.mean(unl_frac)), 6), "max": round(float(np.max(unl_frac)), 6)},
        }

    split_sites = {s: set(sites[s]) for s in SPLITS}
    report["site_overlap"] = {
        f"{a}&{b}": sorted(split_sites[a] & split_sites[b])
        for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]
    }
    report["image_sizes"] = dict(sizes)
    report["status"] = "PASS" if not errors else "FAIL"
    report["partial"] = max_per_split is not None
    return report


def write_markdown(report: dict[str, Any], path: Path) -> None:
    """Human-readable summary of the JSON report."""
    lines = [f"# CoralscapesV2 validation report", "",
             f"- Root: `{report['root']}`", f"- Status: **{report['status']}**"
             + (" (partial run, --max-per-split)" if report["partial"] else ""),
             f"- Image sizes (W x H): {report['image_sizes']}",
             f"- Site overlap between splits: {report['site_overlap']}", "",
             "| Split | Rows | Checked | Sites | Classes present | Unlabeled px | Alive | Bleached | Dead | Algae-covered |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in report["splits"].items():
        c = r["coral_pixel_share_by_state"]
        lines.append(f"| {s} | {r['rows_in_files']} | {r['rows_checked']} | {len(r['sites'])} | "
                     f"{r['classes_present']} | {r['unlabeled_pixel_share']:.2%} | {c['alive']:.2%} | "
                     f"{c['bleached']:.2%} | {c['dead']:.2%} | {c['algae_covered']:.2%} |")
    lines += ["", "## Errors", ""] + ([f"- {e}" for e in report["errors"][:200]] or ["None."])
    lines += ["", "## Warnings", ""] + ([f"- {w}" for w in report["warnings"][:200]] or ["None."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="dataset root (overrides env/config)")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs/config.yaml"))
    ap.add_argument("--max-per-split", type=int, default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports/dataset_validation"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text())
    root = resolve_root(args.root, cfg)
    if not (root / "id2label.json").exists():
        log.error("Dataset not found at %s. See docs/DATASET_SETUP.md for the download procedure.", root)
        return 2
    report = validate(root, cfg["dataset"]["expected_split_sizes"], args.max_per_split)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, out.with_suffix(".md"))
    log.info("status=%s errors=%d warnings=%d -> %s.{json,md}", report["status"],
             len(report["errors"]), len(report["warnings"]), out)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
