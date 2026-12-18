"""Export 4 TEST-split images (spread over coral coverage) as app samples -> data/samples/*.jpg

Chosen deterministically by ground-truth coverage quantiles from data/processed/index.csv.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.parquet_source import load_stems  # noqa: E402
from src.utils import load_config, resolve  # noqa: E402


def main() -> int:
    cfg = load_config()
    rows = [r for r in csv.DictReader(open(resolve(cfg["preprocess"]["processed_root"]) / "index.csv"))
            if r["split"] == "test" and r["coral_frac_of_labelled"]]
    rows.sort(key=lambda r: float(r["coral_frac_of_labelled"]))
    picks = []
    for q in (0.35, 0.6, 0.8, 0.95):
        r = rows[int(q * (len(rows) - 1))]
        if r["site"] in {p["site"] for p in picks}:   # prefer different sites
            r = next((x for x in rows[int(q * (len(rows) - 1)):] if x["site"] not in {p["site"] for p in picks}), r)
        picks.append(r)
    out = resolve("data/samples")
    out.mkdir(parents=True, exist_ok=True)
    samples = load_stems(resolve(cfg["dataset"]["root"]), "test", {p["stem"] for p in picks})
    lines = ["# Sample images", "", "Test-split frames from CoralscapesV2 (Apache-2.0, Sauder et al. 2026), re-encoded as JPEG q=92.", "",
             "| File | Site | Ground-truth coral coverage (labelled px) |", "|---|---|---|"]
    for p in picks:
        Image.fromarray(samples[p["stem"]].image).save(out / f"{p['stem']}.jpg", quality=92)
        lines.append(f"| {p['stem']}.jpg | {p['site']} | {float(p['coral_frac_of_labelled']) * 100:.1f}% |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
