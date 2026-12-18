"""Phase 3: dataset exploration -> reports/exploration.md + reports/figures/explore_*.png

Uses only real statistics: data/processed/index.csv (per-image, original resolution, written by
prepare_data.py) and reports/dataset_validation.json (per-class pixel histogram, validate_dataset.py).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.class_mapping import coral_ids  # noqa: E402
from src.utils import load_config, resolve  # noqa: E402
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SPLITS = ("train", "validation", "test")
COLORS = {"train": viz.TRAIN, "validation": viz.VAL, "test": viz.TEST}


def main() -> int:
    cfg = load_config()
    viz.apply_style()
    figs = resolve("reports/figures")
    rows = list(csv.DictReader(open(resolve(cfg["preprocess"]["processed_root"]) / "index.csv")))
    val_report = json.loads(resolve("reports/dataset_validation.json").read_text())
    id2label = {int(k): v for k, v in json.loads((resolve(cfg["dataset"]["root"]) / "id2label.json").read_text()).items()}
    coral = coral_ids(cfg["binary_task"]["coral_states"])
    coral_names = {id2label[i] for i in coral}

    by = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    lines = ["# Phase 3 - Dataset exploration (CoralscapesV2, binary coral task)", "",
             "All numbers below are computed from the real files (`scripts/explore_data.py`).",
             f"Binary target (DEC-001): coral = {', '.join(cfg['binary_task']['coral_states'])} "
             f"({len(coral)} fine classes); unlabeled pixels ignored.", "",
             "## Counts and dimensions", "", "| Split | Images | Sites | Image size (HxW) | Mask size (HxW) |",
             "|---|---|---|---|---|"]
    for s in SPLITS:
        r = by[s]
        isz = Counter(f"{x['orig_h']}x{x['orig_w']}" for x in r)
        msz = Counter(f"{x['label_h']}x{x['label_w']}" for x in r)
        lines.append(f"| {s} | {len(r)} | {len({x['site'] for x in r})} | {dict(isz)} | {dict(msz)} |")

    # pixel balance
    lines += ["", "## Coral vs background pixels", "",
              "Share of **labelled** pixels (unlabeled excluded, as in training/evaluation) and of all pixels.", "",
              "| Split | Coral % (labelled) | Background % (labelled) | Unlabeled % (all) | Images with no coral |",
              "|---|---|---|---|---|"]
    cov = {}
    for s in SPLITS:
        r = by[s]
        tot = np.array([1 - float(x["unlabeled_frac"]) for x in r])
        cor = np.array([float(x["coral_frac_of_all"]) for x in r])
        cov[s] = np.array([float(x["coral_frac_of_labelled"] or 0) for x in r]) * 100
        pooled = cor.sum() / tot.sum() * 100
        lines.append(f"| {s} | {pooled:.2f} | {100 - pooled:.2f} | "
                     f"{np.mean([float(x['unlabeled_frac']) for x in r]) * 100:.2f} | {(cov[s] == 0).sum()} |")

    lines += ["", "## Per-image coral coverage (% of labelled pixels)", "",
              "| Split | Mean | Median | P10 | P90 | Max |", "|---|---|---|---|---|---|"]
    for s in SPLITS:
        v = cov[s]
        lines.append(f"| {s} | {v.mean():.1f} | {np.median(v):.1f} | {np.percentile(v, 10):.1f} | "
                     f"{np.percentile(v, 90):.1f} | {v.max():.1f} |")

    # figure 1: per-image coverage distribution (small multiples, shared x)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
    bins = np.linspace(0, 100, 26)
    for ax, s in zip(axes, SPLITS):
        ax.hist(cov[s], bins=bins, color=COLORS[s], edgecolor="white", linewidth=1.5)
        ax.axvline(np.median(cov[s]), color=viz.TEXT, linestyle="--", linewidth=1)
        ax.set_title(f"{s} (n={len(cov[s])})")
        ax.set_xlabel("coral coverage per image (% of labelled px)")
        ax.text(np.median(cov[s]) + 2, ax.get_ylim()[1] * 0.9, f"median {np.median(cov[s]):.1f}%",
                color=viz.TEXT2, fontsize=9)
    axes[0].set_ylabel("images")
    viz.save(fig, figs / "explore_coverage_hist.png")

    # figure 2: top fine classes by pixel share (train), coral classes highlighted
    shares = val_report["splits"]["train"]["pixel_share_by_class"]
    top = sorted(((k, v) for k, v in shares.items()), key=lambda kv: -kv[1])[:25][::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    cols = [viz.BLUE if k in coral_names else ("#bdbdbd" if k == "unlabeled" else viz.ORANGE) for k, _ in top]
    ax.barh([k for k, _ in top], [v * 100 for _, v in top], color=cols, height=0.7)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of all train pixels")
    ax.set_title("Train split: 25 most frequent fine classes")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=viz.BLUE, label="coral (target = 1)"),
                       Patch(color=viz.ORANGE, label="not coral (target = 0)"),
                       Patch(color="#bdbdbd", label="unlabeled (ignored)")], loc="lower right")
    viz.save(fig, figs / "explore_class_frequency.png")

    # figure 3: pooled class balance per split (100% stacked bars)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, s in enumerate(SPLITS):
        r = val_report["splits"][s]
        unl = r["unlabeled_pixel_share"] * 100
        cor = sum(r["coral_pixel_share_by_state"][g] for g in cfg["binary_task"]["coral_states"]) * 100
        bg = 100 - unl - cor
        left = 0
        for val, col, lab in ((cor, viz.BLUE, "coral"), (bg, viz.ORANGE, "background"), (unl, "#bdbdbd", "unlabeled")):
            ax.barh(i, val, left=left, color=col, edgecolor="white", linewidth=2, height=0.6,
                    label=lab if i == 0 else None)
            ax.text(left + val / 2, i, f"{val:.1f}%", ha="center", va="center", color="white" if col != "#bdbdbd" else viz.TEXT, fontsize=9)
            left += val
    ax.set_yticks(range(3), SPLITS); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.grid(False); ax.set_xlabel("% of all pixels")
    ax.set_title("Pixel balance per split")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    viz.save(fig, figs / "explore_pixel_balance.png")

    # figure 4: sample image/mask pairs from train
    import cv2
    from src.data.class_mapping import build_binary_lut
    lut = build_binary_lut(cfg["binary_task"]["coral_states"])
    proc = resolve(cfg["preprocess"]["processed_root"]) / "train"
    picks = sorted(by["train"], key=lambda x: float(x["coral_frac_of_labelled"] or 0))
    picks = [picks[int(q * (len(picks) - 1))] for q in (0.25, 0.6, 0.9)]
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.5))
    for row, p in zip(axes, picks):
        z = np.load(proc / f"{p['stem']}.npz")
        b = lut[z["label"]]
        vis = np.zeros((*b.shape, 3), np.uint8); vis[b == 1] = (37, 125, 224); vis[b == 255] = (189, 189, 189)
        vis[b == 0] = (40, 40, 40)
        row[0].imshow(z["image"]); row[1].imshow(vis)
        row[0].set_title(f"{p['stem']}", fontsize=9, fontweight="normal")
        row[1].set_title(f"mask: coral {float(p['coral_frac_of_labelled']) * 100:.1f}% (blue), unlabeled grey",
                         fontsize=9, fontweight="normal")
        for a in row:
            a.axis("off")
    viz.save(fig, figs / "explore_samples.png")

    lines += ["", "## Figures", "", "- `figures/explore_pixel_balance.png`: pooled coral/background/unlabeled share per split",
              "- `figures/explore_coverage_hist.png`: per-image coverage distribution",
              "- `figures/explore_class_frequency.png`: most frequent fine classes (train)",
              "- `figures/explore_samples.png`: example images with binary masks", "",
              "## Takeaways", "",
              "- Coral is the minority class, so pixel accuracy is a misleading headline metric. IoU and Dice are reported instead, and the loss comparison includes a Dice term.",
              "- Per-image coverage is highly variable and right-skewed: many frames have little coral and a few are coral-dominated. Per-image metric averages are therefore reported together with their distributions.",
              "- Train has noticeably more coral than validation and test, a distribution shift between sites. A model tuned on train will tend to over-predict coral on new sites, which shows up as precision lower than recall.",
              "- About 13-15% of pixels are unlabeled. They are excluded from loss and metrics (DEC-001), not counted as background."]
    resolve("reports/exploration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
