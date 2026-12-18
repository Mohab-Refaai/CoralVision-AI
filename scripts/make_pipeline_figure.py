"""Draw the end-to-end pipeline diagram -> reports/figures/pipeline.png (numbers read from result files)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import viz  # noqa: E402
from src.utils import resolve  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402


def main() -> int:
    t = json.loads(resolve("reports/test_results.json").read_text())
    f = t["final_model"]
    u = t["test_per_image"][f]
    steps = [
        ("1  Dataset", "CoralscapesV2 (Red Sea)\n2,433 images, 95 classes\nofficial train/val/test"),
        ("2  Validate", "format, sizes, label ids,\nduplicates, site overlap\nstatus PASS"),
        ("3  Binary labels", "coral = alive + bleached\n(44 classes) = 1\nunlabeled = ignored"),
        ("4  Preprocess", "cache 512x1024\ninput 256x512\nnormalise, augment (train)"),
        ("5  Train", "U-Net (scratch) and\nResNet34-U-Net (ImageNet)\nBCE vs BCE+Dice"),
        ("6  Select on validation", "best loss, threshold,\nclean-up and model\n(test never used)"),
        ("7  Test once", f"473 images, 5 unseen sites\nIoU {u['iou']['mean']:.3f}  Dice {u['dice']['mean']:.3f}\nvs Otsu baseline"),
        ("8  App", "mask at original size\ncoverage %, regions,\nGradio + HF Space"),
    ]
    viz.apply_style()
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_xlim(0, 4); ax.set_ylim(0, 2); ax.axis("off")
    w, h = 0.86, 0.78
    pos = [(0.07 + i * 0.98, 1.12) for i in range(4)] + [(0.07 + (3 - i) * 0.98, 0.1) for i in range(4)]
    fills = ["#e9f3f6"] * 4 + ["#e9f3f6", "#fde7ee", "#fde7ee", "#e3f1ef"]
    for (x, y), (title, body), fc in zip(pos, steps, fills):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.05", fc=fc, ec="#0b3954", lw=1.4))
        ax.text(x + 0.04, y + h - 0.1, title, fontsize=11.5, fontweight="bold", color="#0b3954", va="top")
        ax.text(x + 0.04, y + h - 0.28, body, fontsize=9.2, color=viz.TEXT, va="top", linespacing=1.35)
    arrow = dict(arrowstyle="-|>", mutation_scale=16, color="#0b3954", lw=1.6)
    for i in range(3):
        ax.add_patch(FancyArrowPatch((pos[i][0] + w, 1.51), (pos[i + 1][0], 1.51), **arrow))
    ax.add_patch(FancyArrowPatch((pos[3][0] + w / 2, 1.12), (pos[4][0] + w / 2, 0.1 + h), **arrow))
    for i in range(4, 7):
        ax.add_patch(FancyArrowPatch((pos[i][0], 0.49), (pos[i + 1][0] + w, 0.49), **arrow))
    out = viz.save(fig, resolve("reports/figures/pipeline.png"))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
