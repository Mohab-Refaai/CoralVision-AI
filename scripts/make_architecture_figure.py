"""Three-panel method overview (Otsu / standard U-Net / ResNet34-U-Net) -> reports/figures/architecture_overview.png

Everything shown is real: the same test sample, the masks each method actually produced, the Otsu threshold
computed on that image, and layer shapes as measured in the code (see reports/architecture.md).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.baseline.classical import FEATURES  # noqa: E402
from src.inference.predictor import CoralPredictor  # noqa: E402

BLUE_HDR, GREEN_HDR, PURPLE_HDR = "#1f4e8c", "#2e7d32", "#5b2a86"
ENC, DEC, BOT, SKIP = "#5b9bf0", "#a5d6a7", "#8e7cc3", "#7e57c2"


def box(ax, x, y, w, h, text, fc, ec="#2b4c7e", fs=10, bold=False, tc="#0f2733", r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p, q, color="#222222", style="-|>", ls="-", lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=lw, linestyle=ls))


def picture(fig, ax, img, x, y, w, h, cmap=None):
    """Place an image inside panel axes coordinates (0..1)."""
    bb = ax.get_position()
    sub = fig.add_axes([bb.x0 + x * bb.width, bb.y0 + y * bb.height, w * bb.width, h * bb.height])
    sub.imshow(img, cmap=cmap)
    sub.set_xticks([]); sub.set_yticks([])
    for s in sub.spines.values():
        s.set_color("#333333"); s.set_linewidth(0.8)
    return sub


def unet_diagram(ax, enc_labels, bot_label, dec_steps, x0=0.22, xd0=0.68, y0=0.20, top=0.60):
    """Draw a U: encoder blocks down the left, bottleneck, decoder up the right, dashed skips."""
    n = len(enc_labels)
    ys = np.linspace(top, y0 + 0.10, n)
    for i, (lab, y) in enumerate(zip(enc_labels, ys)):
        x = x0 + i * 0.04
        box(ax, x, y, 0.09, 0.055, "", ENC, ec="#2b5fb0")
        ax.text(x - 0.015, y + 0.027, lab, ha="right", va="center", fontsize=8.6)
        xd = xd0 - i * 0.04
        box(ax, xd, y, 0.09, 0.055, "", DEC, ec="#4c9a52")
        arrow(ax, (x + 0.09, y + 0.027), (xd, y + 0.027), color=SKIP, ls="--", lw=1.3)
        if i < n - 1:
            arrow(ax, (x + 0.045, y), (x + 0.065, ys[i + 1] + 0.055), lw=1.2)
            arrow(ax, (xd + 0.025, ys[i + 1] + 0.055), (xd + 0.045, y), lw=1.2)
    by = y0
    box(ax, 0.30, by, 0.40, 0.075, bot_label, BOT, ec="#5b4a9e", fs=9, tc="white", bold=True)
    arrow(ax, (x0 + (n - 1) * 0.04 + 0.045, ys[-1]), (0.40, by + 0.075), lw=1.2)
    arrow(ax, (0.60, by + 0.075), (xd0 - (n - 1) * 0.04 + 0.045, ys[-1]), lw=1.2)
    ax.text(x0 + 0.045, top + 0.075, "encoder\n(contracting)", ha="center", fontsize=9, color="#2b5fb0", fontweight="bold")
    ax.text(xd0 + 0.045, top + 0.075, "decoder\n(expanding)", ha="center", fontsize=9, color="#2e7d32", fontweight="bold")
    ax.text(0.5, top + 0.075, "skip\nconnections", ha="center", fontsize=8.5, color=SKIP)
    for i, (lab, y) in enumerate(zip(dec_steps, ys)):
        ax.text(xd0 - i * 0.04 + 0.10, y + 0.027, lab, ha="left", va="center", fontsize=8.6)


def main() -> int:
    sample = sorted((ROOT / "data" / "samples").glob("*.jpg"))[1]
    rgb = np.asarray(Image.open(sample).convert("RGB"))
    tun = json.loads((ROOT / "reports" / "test_results.json").read_text())["validation_tuning"]
    work = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)
    feat = cv2.GaussianBlur(FEATURES["red_minus_blue"](work), (5, 5), 0)
    t_otsu, otsu_mask = cv2.threshold(feat, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_unet = CoralPredictor(ROOT / "checkpoints" / "bce_dice" / "best.pt").predict_proba(rgb) >= tun["unet"]["best_threshold"]
    m_res = CoralPredictor(ROOT / "checkpoints" / "best_model.pt").predict_proba(rgb) >= tun["resnet34_unet"]["best_threshold"]

    fig = plt.figure(figsize=(19, 9.6))
    axes = [fig.add_axes([0.01 + i * 0.33, 0.02, 0.315, 0.96]) for i in range(3)]
    titles = [("1. Otsu thresholding", "(classical baseline)", BLUE_HDR), ("2. Standard U-Net", "(from scratch)", GREEN_HDR),
              ("3. ResNet34-U-Net", "(final model)", PURPLE_HDR)]
    for ax, (t1, t2, col) in zip(axes, titles):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=col, lw=2.5))
        ax.add_patch(FancyBboxPatch((0.005, 0.885), 0.99, 0.11, boxstyle="round,pad=0,rounding_size=0.03", fc=col, ec=col))
        ax.text(0.5, 0.955, t1, ha="center", va="center", fontsize=19, color="white", fontweight="bold")
        ax.text(0.5, 0.908, t2, ha="center", va="center", fontsize=13, color="white")

    # ---- panel 1: Otsu
    a = axes[0]
    picture(fig, a, rgb, 0.05, 0.69, 0.40, 0.17)
    picture(fig, a, otsu_mask, 0.55, 0.69, 0.40, 0.17, cmap="gray")
    arrow(a, (0.46, 0.775), (0.54, 0.775))
    a.text(0.25, 0.66, "input image\n(1024 × 2048, run at 512 × 1024)", ha="center", va="top", fontsize=9.5)
    a.text(0.75, 0.66, f"binary mask\n(coral on {otsu_mask.mean():.0%} of the image)", ha="center", va="top", fontsize=9.5)
    box(a, 0.22, 0.52, 0.56, 0.06, "colour feature: red − blue\n(chosen on validation from 14 options)", "#dbe8f7", fs=9)
    box(a, 0.22, 0.43, 0.56, 0.05, "Gaussian blur + Otsu threshold", "#dbe8f7", fs=9.5)
    box(a, 0.22, 0.35, 0.56, 0.05, "mask (1 = above threshold)", "#dbe8f7", fs=9.5)
    arrow(a, (0.5, 0.52), (0.5, 0.48)); arrow(a, (0.5, 0.43), (0.5, 0.40))
    bb = a.get_position()
    sub = fig.add_axes([bb.x0 + 0.14 * bb.width, bb.y0 + 0.07 * bb.height, 0.78 * bb.width, 0.22 * bb.height])
    sub.hist(feat.ravel(), bins=128, color="#5b9bf0", edgecolor="none", log=True)
    sub.axvline(t_otsu, color="#d32f2f", ls="--", lw=1.6)
    sub.text(t_otsu + 3, sub.get_ylim()[1] * 0.3, f"Otsu threshold = {t_otsu:.0f}", color="#d32f2f", fontsize=9)
    sub.set_xlabel("red − blue feature (0–255)", fontsize=9); sub.set_ylabel("pixels (log scale)", fontsize=9)
    sub.tick_params(labelsize=7.5)
    for s in ("top", "right"):
        sub.spines[s].set_visible(False)

    # ---- panel 2: standard U-Net (shapes measured in reports/architecture.md)
    b = axes[1]
    picture(fig, b, rgb, 0.05, 0.71, 0.30, 0.13)
    picture(fig, b, m_unet, 0.66, 0.71, 0.30, 0.13, cmap="gray")
    b.text(0.20, 0.865, "input 3 × 256 × 512", ha="center", fontsize=9.5)
    b.text(0.81, 0.865, "output 1 × 256 × 512", ha="center", fontsize=9.5)
    b.text(0.5, 0.78, "U-Net (4 levels)", ha="center", fontsize=10, fontweight="bold", color="#2e7d32")
    unet_diagram(b, ["32×256×512", "64×128×256", "128×64×128", "256×32×64"], "bottleneck\n512 × 16 × 32",
                 ["32×256×512", "64×128×256", "128×64×128", "256×32×64"], x0=0.22, xd0=0.62)
    box(b, 0.04, 0.025, 0.92, 0.11, "Encoder: 4 × (two 3×3 conv + BN + ReLU, then 2×2 max-pool).\n"
        "Decoder: 4 × (2×2 transposed conv, concat skip, two 3×3 conv).\n1×1 conv → 1 logit per pixel.  7,763,041 parameters.",
        "#dbe8f7", fs=8.8)

    # ---- panel 3: ResNet34-U-Net
    c = axes[2]
    picture(fig, c, rgb, 0.05, 0.71, 0.30, 0.13)
    picture(fig, c, m_res, 0.66, 0.71, 0.30, 0.13, cmap="gray")
    c.text(0.20, 0.865, "input 3 × 256 × 512", ha="center", fontsize=9.5)
    c.text(0.81, 0.865, "output 1 × 256 × 512", ha="center", fontsize=9.5)
    c.text(0.505, 0.775, "ResNet34 encoder\n+ U-Net decoder", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PURPLE_HDR)
    unet_diagram(c, ["stem 64×128×256", "layer1 64×64×128", "layer2 128×32×64", "layer3 256×16×32"],
                 "layer4 = bottleneck\n512 × 8 × 16",
                 ["32×128×256", "64×64×128", "128×32×64", "256×16×32"], x0=0.28, xd0=0.68)
    box(c, 0.04, 0.025, 0.92, 0.11, "Encoder: pre-trained ResNet34, 5 downsamplings (to H/32).\n"
        "Decoder: 5 transposed-conv up-steps, 4 skips; the 5th step gives 16 × 256 × 512.\n"
        "1×1 conv → 1 logit per pixel.  24,349,441 parameters.", "#ece4f7", ec="#5b4a9e", fs=8.8)

    out = ROOT / "reports" / "figures" / "architecture_overview.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(out, "| otsu threshold", t_otsu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
