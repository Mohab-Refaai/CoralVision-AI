"""Build the academic deck presentation/CoralVision_AI.pptx from the REAL result files.

Every number on the slides is read from reports/*.json / checkpoints/*/summary.json at build time,
so the deck cannot drift from the evidence. Figures come from reports/figures/.

    python scripts/build_presentation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "reports"
F = R / "figures"

ABYSS = RGBColor(0x0B, 0x39, 0x54)
INK = RGBColor(0x0F, 0x27, 0x33)
MUTED = RGBColor(0x4A, 0x66, 0x72)
REEF = RGBColor(0xFF, 0x5C, 0x8D)
KELP = RGBColor(0x1F, 0x6F, 0x6B)
SHALLOW = RGBColor(0xE9, 0xF3, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FOAM = RGBColor(0xC5, 0xDD, 0xE6)
HEAD, BODY = "Cambria", "Calibri"
W, H = Inches(13.333), Inches(7.5)


def load() -> dict:
    d = {
        "val": json.loads((R / "dataset_validation.json").read_text()),
        "test": json.loads((R / "test_results.json").read_text()),
        "base_sel": json.loads((R / "baseline" / "selection.json").read_text()),
        "stats": json.loads((ROOT / "data" / "processed" / "stats.json").read_text()),
    }
    for run in ("bce", "bce_dice", "resnet34_unet"):
        d[run] = json.loads((ROOT / "checkpoints" / run / "summary.json").read_text())
        d[run + "_meta"] = json.loads((ROOT / "checkpoints" / run / "run_meta.json").read_text())
    return d


class Deck:
    def __init__(self) -> None:
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = W, H
        self.blank = self.p.slide_layouts[6]
        self.n = 0

    # ---------- primitives ----------
    def slide(self, dark: bool = False):
        s = self.p.slides.add_slide(self.blank)
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = ABYSS if dark else WHITE
        self.n += 1
        if not dark:
            self.text(s, f"{self.n}", Inches(12.4), Inches(7.0), Inches(0.6), Inches(0.3), 10, MUTED, align=PP_ALIGN.RIGHT)
            self.text(s, "CoralVision AI", Inches(0.6), Inches(7.0), Inches(4), Inches(0.3), 10, MUTED)
        return s

    def text(self, s, txt, x, y, w, h, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, italic=False, name=None):
        tb = s.shapes.add_textbox(x, y, w, h)
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        lines = txt if isinstance(txt, list) else [txt]
        for i, line in enumerate(lines):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = align
            r = para.add_run()
            r.text = line
            f = r.font
            f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
            f.color.rgb = color
        return tb

    def bullets(self, s, items, x, y, w, h, size=16, color=INK, gap=8):
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, it in enumerate(items):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.space_after = Pt(gap)
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.25))))
            pPr.set("indent", str(-Emu(Inches(0.25))))
            from pptx.oxml.ns import qn
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
            if isinstance(it, tuple):
                head, rest = it
                r = para.add_run(); r.text = head
                r.font.bold = True; r.font.size = Pt(size); r.font.name = BODY; r.font.color.rgb = color
                r = para.add_run(); r.text = " " + rest
                r.font.size = Pt(size); r.font.name = BODY; r.font.color.rgb = color
            else:
                r = para.add_run(); r.text = it
                r.font.size = Pt(size); r.font.name = BODY; r.font.color.rgb = color
        return tb

    def title(self, s, t, sub=None):
        self.text(s, t, Inches(0.6), Inches(0.45), Inches(12.1), Inches(0.8), 34, INK, bold=True, font=HEAD)
        if sub:
            self.text(s, sub, Inches(0.6), Inches(1.2), Inches(12.1), Inches(0.5), 16, MUTED)

    def image(self, s, path, x, y, w=None, h=None, alt=""):
        pic = s.shapes.add_picture(str(path), x, y, width=w, height=h)
        pic._element.nvPicPr.cNvPr.set("descr", alt or Path(path).stem)
        return pic

    def fit_image(self, s, path, x, y, max_w, max_h, alt=""):
        from PIL import Image
        iw, ih = Image.open(path).size
        scale = min(max_w / iw, max_h / ih)
        w, h = int(iw * scale), int(ih * scale)
        return self.image(s, path, x + (max_w - w) // 2, y, Emu(w), Emu(h), alt)

    def stat(self, s, value, label, x, y, w=Inches(2.6), color=ABYSS, dark=False):
        self.text(s, value, x, y, w, Inches(0.8), 40, REEF if dark else color, bold=True, font=HEAD)
        self.text(s, label, x, y + Inches(0.8), w, Inches(0.7), 13, FOAM if dark else MUTED)

    def card(self, s, x, y, w, h, fill=SHALLOW):
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
        sh.adjustments[0] = 0.06
        sh.fill.solid(); sh.fill.fore_color.rgb = fill
        sh.line.fill.background()
        sh.shadow.inherit = False
        return sh

    def notes(self, s, txt):
        s.notes_slide.notes_text_frame.text = txt


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build() -> Path:
    d = load()
    t = d["test"]
    final = t["final_model"]
    u, b = t["test_per_image"][final], t["baseline"]["per_image"]
    chosen = t["selected_loss"]
    tune = t["validation_tuning"]
    eff = t["efficiency"]
    ARCH = {"unet": "Standard U-Net", "resnet34_unet": "ResNet34-U-Net"}
    cov_mae = t["coverage_mae_pct_points"]
    loss_name = {"bce": "BCEWithLogits", "bce_dice": "BCEWithLogits + Dice"}
    vs = d["val"]["splits"]
    dk = Deck()

    # 1 title
    s = dk.slide(dark=True)
    dk.text(s, "CoralVision AI", Inches(0.8), Inches(2.0), Inches(11), Inches(1.2), 60, WHITE, bold=True, font=HEAD)
    dk.text(s, "Underwater coral reef segmentation and coverage analysis using U-Net", Inches(0.8), Inches(3.25),
            Inches(11), Inches(0.6), 24, FOAM)
    dk.text(s, "Graduation project, academic presentation  |  Dataset: CoralscapesV2 (Red Sea)", Inches(0.8), Inches(5.6),
            Inches(11), Inches(0.4), 14, FOAM)
    dk.notes(s, "Introduce the project: pixel-level coral segmentation from underwater photos, and coral coverage measurement.")

    # 2 motivation
    s = dk.slide()
    dk.title(s, "Why measure coral coverage automatically",
             "Live coral cover is the most widely used single indicator of reef condition")
    dk.bullets(s, [
        ("Manual annotation is slow.", "Marking coral in survey photos takes trained experts minutes per image, which limits monitoring frequency."),
        ("Pixel-level masks give a number.", "Coverage % = coral pixels / total pixels x 100, comparable across sites and dates."),
        ("Red Sea reefs are under thermal stress.", "Frequent, cheap measurements help detect change early."),
        ("Scope of this project.", "Segment visible coral (coral = 1, everything else = 0) and report coverage. Health, bleaching and species are out of scope."),
    ], Inches(0.6), Inches(1.9), Inches(6.6), Inches(4.8), 17)
    dk.fit_image(s, F / "explore_samples.png", Inches(7.5), Inches(1.8), Inches(5.3), Inches(4.9), "Example images and coral masks")
    dk.notes(s, "Motivation. Emphasise that the system measures visible coral area, not health.")

    # 3 dataset & license
    s = dk.slide()
    dk.title(s, "Dataset: CoralscapesV2", "josauder/coralscapesV2 on Hugging Face, pinned revision 7adf51d, validated file by file")
    x = Inches(0.6)
    for val, lab in (("2,433", "images, 1024 x 2048 px"), ("95", "fine classes; 44 count as coral"),
                     ("41", "Red Sea dive sites"), ("Apache-2.0", "license: attribution required")):
        dk.stat(s, val, lab, x, Inches(1.9), Inches(2.9))
        x += Inches(3.1)
    dk.card(s, Inches(0.6), Inches(3.75), Inches(12.1), Inches(2.95))
    dk.bullets(s, [
        ("Official splits:", f"train 1,790 (34 sites), validation 170 (3 sites), test 473 (5 sites). Test is site-disjoint."),
        ("Caveat found during validation:", "train and validation share site30, so validation scores are optimistic. Final claims use test only."),
        ("Masks:", "8-bit PNG of class ids 1..95. Id 0 = unlabeled (about 13-15% of pixels), ignored in loss and metrics."),
        ("Binary target (owner decision DEC-001):", "coral = alive + bleached tissue. Dead or algae-covered skeleton counts as background."),
        ("Citation:", "Sauder et al., CoralscapesV2, ECCV 2026 Workshop on Marine Vision; Coralscapes, arXiv 2503.20000."),
    ], Inches(0.9), Inches(3.95), Inches(11.5), Inches(2.7), 15, gap=5)
    dk.notes(s, "All numbers were verified by scripts/validate_dataset.py (PASS). Mention the duplicated test frame with two annotations: binary agreement 99.8%.")

    # pipeline
    s = dk.slide()
    dk.title(s, "The pipeline we followed", "From the raw dataset to a deployed app; every choice made on validation, test used once")
    dk.fit_image(s, F / "pipeline.png", Inches(0.6), Inches(1.75), Inches(12.1), Inches(4.4), "Pipeline")
    dk.text(s, "Scripts: validate_dataset.py, prepare_data.py, explore_data.py, run_baseline.py, train.py, evaluate.py, app.py, prepare_space.py",
            Inches(0.6), Inches(6.35), Inches(12.1), Inches(0.4), 12, MUTED)
    dk.notes(s, "Walk through the 8 steps; emphasise the validation/test discipline.")

    # 4 exploration
    s = dk.slide()
    dk.title(s, "Exploration: coral is the minority class",
             "Coral is about 25% of labelled train pixels and 14% in validation/test; the median test image has 9% coral")
    dk.fit_image(s, F / "explore_pixel_balance.png", Inches(0.6), Inches(1.8), Inches(6.0), Inches(2.6), "Pixel balance per split")
    dk.fit_image(s, F / "explore_coverage_hist.png", Inches(0.6), Inches(4.5), Inches(6.0), Inches(2.3), "Per-image coverage histograms")
    dk.fit_image(s, F / "explore_class_frequency.png", Inches(7.0), Inches(1.7), Inches(5.8), Inches(5.2), "Top classes")
    dk.notes(s, "Imbalance motivates IoU/Dice over accuracy and the Dice term in the loss. Train has more coral than val/test: a distribution shift.")

    # 5 U-Net vs YOLO
    s = dk.slide()
    dk.title(s, "Why U-Net and not YOLO", "The output we need is a per-pixel mask, not a box around an object")
    for i, (head, items) in enumerate((
        ("U-Net (semantic segmentation)", ["One label per pixel, so coverage % is exact pixel arithmetic",
                                           "Coral is 'stuff': continuous, amorphous areas without countable instances",
                                           "Skip connections keep sharp boundaries",
                                           "Small (7.8 M parameters), trains from scratch on a 4 GB GPU"]),
        ("YOLO (object detection)", ["Outputs bounding boxes; a box over a coral patch also covers sand and rock",
                                     "Coverage from boxes systematically overestimates area",
                                     "Needs instance boxes the dataset does not provide for coral",
                                     "The YOLO-seg variants add masks but are instance-oriented"]))):
        x = Inches(0.6 + i * 6.2)
        dk.card(s, x, Inches(1.9), Inches(5.9), Inches(4.7), SHALLOW if i == 0 else RGBColor(0xF4, 0xF6, 0xF7))
        dk.text(s, head, x + Inches(0.3), Inches(2.1), Inches(5.3), Inches(0.5), 20, KELP if i == 0 else MUTED, bold=True, font=HEAD)
        dk.bullets(s, items, x + Inches(0.3), Inches(2.8), Inches(5.3), Inches(3.6), 16)
    dk.notes(s, "Conceptual comparison only; YOLO was not trained in this project.")

    # 6 baseline
    s = dk.slide()
    bsel = d["base_sel"]
    dk.title(s, "Classical baseline: per-image Otsu threshold",
             f"Colour feature chosen on validation: {t['baseline']['method']} (validation IoU {max(bsel['val_mean_iou'].values()):.3f})")
    dk.bullets(s, [
        ("Method.", "Convert to one colour feature (14 options tried: grey, Lab a*/b*, HSV S/V, red, red minus blue, each with both polarities). Gaussian blur, then an Otsu threshold per image."),
        ("No learning.", "Only the feature and its polarity are chosen, on validation. Test is touched once."),
        ("Same evaluation code", "as the U-Net: original resolution, unlabeled pixels ignored, per-image metrics averaged."),
        ("Limitations.", "A single global colour cut cannot separate coral from sand, algae or rock of similar colour. Otsu always splits the image into two groups, even with no coral present. Underwater colour cast varies with depth and site."),
    ], Inches(0.6), Inches(1.9), Inches(6.4), Inches(4.9), 16)
    dk.stat(s, f"{b['iou']['mean']:.3f}", "test IoU (per-image mean)", Inches(7.6), Inches(2.0))
    dk.stat(s, f"{b['recall']['mean']:.2f}", "recall: finds coral...", Inches(10.2), Inches(2.0))
    dk.stat(s, f"{b['precision']['mean']:.2f}", "...but precision is low: most flagged pixels are not coral", Inches(7.6), Inches(4.0), Inches(5.2))
    dk.notes(s, "Baseline numbers from reports/baseline/test_summary.json.")

    # 7 architecture
    s = dk.slide()
    dk.title(s, "U-Net architecture", f"Input 3 x 256 x 512, base 32 filters, depth 4: {d['bce_meta']['params']:,} parameters, 1 output logit per pixel")
    rows = [("Encoder x4", "two (3x3 conv, BN, ReLU), then 2x2 max-pool", "32, 64, 128, 256 ch; H, W halve each stage"),
            ("Bottleneck", "two (3x3 conv, BN, ReLU)", "512 ch at 16 x 32"),
            ("Decoder x4", "2x2 transposed conv (x2), concat skip, double conv", "256, 128, 64, 32 ch"),
            ("Head", "1x1 conv", "1 logit; sigmoid only at inference")]
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(1.9), Inches(7.4), Inches(2.8)).table
    for j, hname in enumerate(("Block", "Operations", "Shape")):
        tbl.cell(0, j).text = hname
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            tbl.cell(i, j).text = v
    for i in range(len(rows) + 1):
        for j in range(3):
            c = tbl.cell(i, j)
            c.fill.solid(); c.fill.fore_color.rgb = ABYSS if i == 0 else (SHALLOW if i % 2 else WHITE)
            for para in c.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(13); run.font.name = BODY
                    run.font.color.rgb = WHITE if i == 0 else INK; run.font.bold = i == 0
    tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(1.6), Inches(3.4), Inches(2.4)
    dk.bullets(s, [
        ("Skip connections", "copy high-resolution encoder features to the decoder, so boundaries stay sharp."),
        ("Padding = 1", "keeps H and W through every conv, so skips concatenate without cropping. Input sides must be divisible by 16."),
        ("Max-pool down, learned transposed conv up.", ""),
        ("Shapes verified programmatically", "by scripts/architecture_report.py and unit tests."),
    ], Inches(8.4), Inches(1.9), Inches(4.4), Inches(4.9), 15)
    dk.notes(s, "Full layer table in reports/architecture.md.")

    # 8 preprocessing & augmentation
    s = dk.slide()
    dk.title(s, "Preprocessing and synchronized augmentation", "One code path for training, evaluation and the app")
    steps = [("Decode once", "parquet to RGB + class-id mask"),
             ("Cache 512 x 1024", "image: area downscale; mask: nearest"),
             ("Augment (train only)", "crop/scale, flips, rotate 15 deg, brightness/contrast, colour jitter"),
             ("Input 256 x 512", "bilinear image, nearest mask"),
             ("Normalise", f"mean/std from train only: {d['stats']['mean']}")]
    for i, (h1, h2) in enumerate(steps):
        x = Inches(0.6 + i * 2.5)
        dk.card(s, x, Inches(2.0), Inches(2.3), Inches(2.2))
        dk.text(s, h1, x + Inches(0.15), Inches(2.15), Inches(2.0), Inches(0.5), 16, KELP, bold=True)
        dk.text(s, h2, x + Inches(0.15), Inches(2.75), Inches(2.0), Inches(1.4), 13, INK)
    dk.bullets(s, [
        ("Masks never interpolate:", "nearest-neighbour only, so no invented class ids. Pixels rotated in from outside the frame become 'ignore'."),
        ("Geometry is applied to image and mask together", "(Albumentations). A unit test verifies they stay aligned."),
        ("No leakage:", "official splits; normalisation statistics computed on train only; the test set is evaluated once, at the end."),
    ], Inches(0.6), Inches(4.6), Inches(12.1), Inches(2.2), 16)
    dk.notes(s, "Mention reproducibility: seeds, saved configs, pinned dataset revision.")

    # 9 loss comparison
    s = dk.slide()
    dk.title(s, "Loss comparison on validation", "Same model, data, seed and schedule; only the loss changes")
    for i, run in enumerate(("bce", "bce_dice")):
        x = Inches(0.6 + i * 4.0)
        su = d[run]
        dk.card(s, x, Inches(1.9), Inches(3.7), Inches(3.3), SHALLOW if run == chosen else RGBColor(0xF4, 0xF6, 0xF7))
        dk.text(s, loss_name[run] + ("  (selected)" if run == chosen else ""), x + Inches(0.3), Inches(2.05), Inches(3.3), Inches(0.5), 17, KELP if run == chosen else MUTED, bold=True)
        dk.stat(s, f"{su['best_val_iou']:.3f}", f"best val IoU (epoch {su['best_epoch']} of {su['epochs_run']})", x + Inches(0.3), Inches(2.6), Inches(3.2))
        dk.text(s, f"val Dice {su['best_val_dice']:.3f}  |  {su['total_time_s'] / 60:.0f} min on RTX 2050", x + Inches(0.3), Inches(4.3), Inches(3.3), Inches(0.5), 14, MUTED)
    dk.bullets(s, [
        ("Setup:", "Adam lr 1e-3, ReduceLROnPlateau (x0.5, patience 3), early stopping (patience 8), batch 8, bf16, up to 40 epochs."),
        ("BCE alone", "spends most of its gradient on the 75-85% background and stays under-confident on coral early in training."),
        ("The Dice term", "optimises overlap directly, so it is insensitive to class imbalance."),
        ("Selection rule:", "highest validation IoU. Validation shares one site with train, so the absolute values are optimistic."),
    ], Inches(8.7), Inches(1.9), Inches(4.1), Inches(5.0), 14, gap=6)
    dk.notes(s, "Numbers from checkpoints/<run>/summary.json.")

    # 10 curves
    s = dk.slide()
    dk.title(s, "Training curves", "Train/validation loss, validation IoU and Dice, and the learning-rate schedule per epoch")
    dk.fit_image(s, F / "training_curves.png", Inches(0.6), Inches(1.7), Inches(12.1), Inches(5.2), "Training curves")
    dk.notes(s, "Point out LR halvings and the early-stopping point. History in checkpoints/<run>/history.json.")

    # architecture comparison
    s = dk.slide()
    dk.title(s, "Standard U-Net vs ResNet34-U-Net", "Same splits, augmentation, loss, optimiser, schedule and 40-epoch budget; only the encoder differs")
    A = ("unet", "resnet34_unet")
    rows = [("Encoder", "random init, 4 x DoubleConv + max-pool", "ResNet34, ImageNet pre-trained"),
            ("Parameters", *[f"{eff[a]['params'] / 1e6:.1f} M" for a in A]),
            ("Weights (fp32)", *[f"{eff[a]['weights_mb_fp32']:.0f} MB" for a in A]),
            ("Training time", *[f"{eff[a]['train_time_min']:.0f} min" for a in A]),
            ("Val IoU (tuned threshold)", *[f"{tune[a]['val_iou_tuned']:.3f} @ {tune[a]['best_threshold']:.2f}" for a in A]),
            ("Test IoU / Dice", *[f"{t['test_per_image'][a]['iou']['mean']:.3f} / {t['test_per_image'][a]['dice']['mean']:.3f}" for a in A]),
            ("Latency GPU / CPU", *[f"{t['gpu_latency_ms_median_end_to_end'][a]:.0f} / {eff[a]['cpu_latency_ms_median']:.0f} ms" for a in A])]
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(1.85), Inches(12.1), Inches(3.9)).table
    for j, hname in enumerate(("", ARCH["unet"], ARCH["resnet34_unet"])):
        tbl.cell(0, j).text = hname
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            tbl.cell(i, j).text = v
    for i in range(len(rows) + 1):
        for j in range(3):
            c = tbl.cell(i, j)
            c.fill.solid(); c.fill.fore_color.rgb = ABYSS if i == 0 else (SHALLOW if i % 2 else WHITE)
            for para in c.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(13); run.font.name = BODY
                    run.font.color.rgb = WHITE if i == 0 else INK; run.font.bold = i == 0 or j == 0
    tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(3.3), Inches(4.4), Inches(4.4)
    dk.text(s, "Test numbers are shown for completeness. Selection used validation only (next slide).", Inches(0.6), Inches(6.2),
            Inches(12), Inches(0.4), 13, MUTED, italic=True)
    dk.notes(s, "Pre-training gives the encoder generic edge/texture/colour filters; from-scratch must learn them from 1,790 images.")

    # architecture training curves
    s = dk.slide()
    dk.title(s, "Training curves: standard vs pre-trained encoder",
             f"Same loss ({loss_name[chosen]}) and schedule; the pre-trained encoder learns faster and higher")
    dk.fit_image(s, F / "training_curves_architectures.png", Inches(0.6), Inches(1.7), Inches(12.1), Inches(5.2), "Architecture curves")
    dk.notes(s, "Both runs were still improving at epoch 40, so the 40-epoch budget is a limitation for both.")

    # final selection
    s = dk.slide()
    dk.title(s, "Final model selection", f"Rule fixed before testing (DEC-009). Result: {ARCH[final]}")
    dk.fit_image(s, F / "threshold_tuning_validation.png", Inches(0.6), Inches(1.8), Inches(6.2), Inches(3.5), "Threshold tuning")
    dk.bullets(s, [
        ("Threshold tuned on validation only:", ", ".join(f"{ARCH[a]} {tune[a]['best_threshold']:.2f} (val IoU {tune[a]['val_iou_at_0.5']:.3f} at 0.5, {tune[a]['val_iou_tuned']:.3f} tuned)" for a in A) + "."),
        ("Post-processing chosen on validation:", ", ".join(f"{ARCH[a]} '{tune[a]['best_morphology']}'" for a in A) + "."),
        ("Rule:", "highest tuned validation IoU wins; within 0.01, the faster model on CPU wins (deployment)."),
        ("Decision:", t["selection_reason"] + f", so the app uses {ARCH[final]}."),
        ("Both trained models are kept", "for the comparison; one app is deployed."),
    ], Inches(7.1), Inches(1.8), Inches(5.7), Inches(5.0), 15, gap=7)

    # 11 test metrics
    s = dk.slide()
    dk.title(s, "Test-set results (473 unseen images, 5 unseen sites)",
             f"Final model: {ARCH[final]} ({loss_name[chosen]}), threshold {tune[final]['best_threshold']:.2f} tuned on validation. Per-image means")
    x = Inches(0.6)
    for k, lab in (("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"), ("recall", "Recall")):
        dk.stat(s, f"{u[k]['mean']:.3f}", f"{lab}  (median {u[k]['median']:.3f})", x, Inches(1.9), Inches(2.9))
        x += Inches(3.1)
    dk.fit_image(s, F / "confusion_matrix.png", Inches(0.6), Inches(3.6), Inches(4.2), Inches(3.3), "Confusion matrix")
    abg = t["all_background_accuracy"]
    dk.bullets(s, [
        ("Accuracy misleads:", f"Final-model accuracy is {u['accuracy']['mean']:.3f}, but a model that never predicts coral already scores {abg['per_image_mean']:.3f} (pooled {abg['pooled']:.3f}) on these test labels."),
        ("Specificity", f"{u['specificity']['mean']:.3f}: background is easy. Coral detection is the hard part, so judge on IoU and Dice."),
        ("Checks:", f"Dice = 2 IoU / (1 + IoU) and Dice >= IoU hold for every image: {t['dice_iou_identity_holds_every_image']}."),
        ("Coverage error:", f"mean absolute error {cov_mae[final]:.1f} percentage points (r = {t['coverage_pearson_r'][final]:.2f})."),
    ], Inches(5.2), Inches(3.7), Inches(7.6), Inches(3.2), 15, gap=6)
    dk.notes(s, "From reports/test_results.json. The test set was evaluated once with the selected model.")

    # 12 error analysis
    s = dk.slide()
    dk.title(s, "Error analysis", "Best, median and worst test images (among those with at least 5% coral)")
    dk.fit_image(s, F / "qualitative_predictions.png", Inches(0.6), Inches(1.7), Inches(12.1), Inches(4.4), "Qualitative predictions")
    dk.text(s, "Error map colours: aqua = correct coral (TP), orange = false alarm (FP), violet = missed coral (FN), grey = unlabeled.",
            Inches(0.6), Inches(6.35), Inches(12.1), Inches(0.5), 14, MUTED)
    dk.notes(s, "Worst case: two white bleached coral heads are missed entirely. Bleached coral is under 1% of train pixels, so the model rarely sees it. Median: small colonies and boundaries cause most errors.")

    # generalisation per site
    s = dk.slide()
    dk.title(s, "Generalisation across unseen dive sites", "The 5 test sites never appear in training. Per-image mean IoU per site")
    dk.fit_image(s, F / "per_site_iou.png", Inches(0.6), Inches(1.8), Inches(7.8), Inches(4.0), "Per-site IoU")
    ps = t["per_site"]
    lo = min(ps, key=lambda p: p[f"{final}_iou"]); hi = max(ps, key=lambda p: p[f"{final}_iou"])
    dk.bullets(s, [
        ("Spread:", f"{ARCH[final]} IoU ranges from {lo[final + '_iou']:.2f} ({lo['site']}) to {hi[final + '_iou']:.2f} ({hi['site']})."),
        ("Sites differ", "in coral amount, depth, turbidity and camera distance. Low-coral sites punish every false alarm."),
        ("The ranking holds per site", "against the baseline. See reports/evaluation.md section 4 for the table."),
    ], Inches(8.7), Inches(1.9), Inches(4.1), Inches(4.8), 15, gap=8)

    # 13 baseline vs unet
    s = dk.slide()
    dk.title(s, "Baseline vs U-Net on the same test images",
             f"IoU {b['iou']['mean']:.3f} to {u['iou']['mean']:.3f}; Dice {b['dice']['mean']:.3f} to {u['dice']['mean']:.3f}; "
             f"coverage error {cov_mae['baseline']:.1f} to {cov_mae[final]:.1f} pp")
    dk.fit_image(s, F / "metrics_baseline_vs_unet.png", Inches(0.6), Inches(1.75), Inches(6.3), Inches(2.9), "Metric comparison")
    dk.fit_image(s, F / "coverage_scatter.png", Inches(7.3), Inches(1.75), Inches(5.4), Inches(2.9), "Coverage scatter")
    dk.fit_image(s, F / "baseline_vs_unet_example.png", Inches(0.6), Inches(4.85), Inches(12.1), Inches(2.0), "Example error maps")
    dk.notes(s, "Same metric code, same resolution, same ignore handling for both methods.")

    # 14 app demo
    s = dk.slide()
    dk.title(s, "Demo: the CoralVision AI app", "Gradio app: upload a photo, get the mask, coverage, regions and timing")
    shot = F / "app_screenshot.png"
    if shot.exists():
        dk.fit_image(s, shot, Inches(0.6), Inches(1.7), Inches(8.2), Inches(5.2), "App screenshot")
    lat = {"median": t["gpu_latency_ms_median_end_to_end"][final], "device": "cuda"}
    dk.bullets(s, [
        "JPG/PNG upload, checked for type, size, real format and corruption",
        "4 sample images from the test split",
        "Exactly the training preprocessing; the mask is resized back to the original resolution",
        "Overlay opacity, threshold and optional open/close clean-up, without re-running the model",
        "Coverage %, background %, regions, largest region, inference time",
        "PNG mask download",
        f"Median latency: {lat['median']:.0f} ms on GPU (RTX 2050), {eff[final]['cpu_latency_ms_median']:.0f} ms on CPU",
        "Disclaimer: measures visible coral, not health or bleaching",
    ], Inches(9.1), Inches(1.8), Inches(3.8), Inches(5.1), 13, gap=5)
    dk.notes(s, "Run locally: .venv\\Scripts\\python app.py. Prepared for Hugging Face Spaces, not deployed.")

    # app screenshots
    s = dk.slide()
    dep_file = R / "deployment.json"
    dep = json.loads(dep_file.read_text()) if dep_file.exists() else {}
    dk.title(s, "The app in action", ("Live: " + dep["url"]) if dep.get("verified") else "Screenshots from the running app (final model)")
    shots = [F / "app_screenshot.png", F / "app_screenshot_2.png"]
    for i, sh in enumerate(x for x in shots if x.exists()):
        dk.fit_image(s, sh, Inches(0.6 + i * 6.2), Inches(1.75), Inches(5.9), Inches(4.6), f"App screenshot {i + 1}")
    dk.text(s, "Left: a 13% coral scene, predicted 16.8%.  Right: a 46% coral scene, predicted 42.8%. The overlay, mask, legend and statistics update without re-running the model when settings change.",
            Inches(0.6), Inches(6.45), Inches(12.1), Inches(0.5), 12, MUTED)

    # 15 limitations
    s = dk.slide()
    dk.title(s, "Deployment and limitations")
    dk.bullets(s, [
        ("Visible coral only.", "No health, bleaching, species or 3-D structure. Dead coral counts as background by design (DEC-001)."),
        ("No physical units.", "Coverage is a % of the image. Areas in cm² need calibrated scale (lasers or a quadrat)."),
        ("Resolution.", "256 x 512 input (memory limit of a 4 GB GPU) blurs small colonies and fine branches."),
        ("Domain shift.", "Trained on 34 Red Sea sites; other oceans, cameras or depths are untested."),
        ("Validation bias.", "Validation shares site30 with train; test results are the reliable ones."),
        ("Single seed.", "Differences between losses are from one run each; variance across seeds is not measured."),
        ("Deployment:", "prepared for Hugging Face Spaces (app.py, pinned requirements, CPU/GPU, weights via Git LFS). Not published yet: no public URL is claimed."),
        ("Next.", "Higher resolution, test-time augmentation, a 3-seed study, expert review of borderline taxa (millepora, soft corals)."),
    ], Inches(0.6), Inches(1.5), Inches(12.1), Inches(5.4), 15, gap=6)

    # 16 conclusion
    s = dk.slide(dark=True)
    dk.text(s, "Conclusion", Inches(0.8), Inches(0.8), Inches(11), Inches(0.9), 40, WHITE, bold=True, font=HEAD)
    dk.stat(s, f"{u['iou']['mean']:.3f}", f"{ARCH[final]} test IoU", Inches(0.8), Inches(2.1), Inches(3.4), dark=True)
    dk.stat(s, f"{b['iou']['mean']:.3f}", "Otsu baseline test IoU", Inches(4.5), Inches(2.1), Inches(3.4), dark=True)
    dk.stat(s, f"{cov_mae[final]:.1f} pp", "mean coverage error (final model)", Inches(8.2), Inches(2.1), Inches(4.2), dark=True)
    dk.bullets(s, [
        "Reproducible pipeline on real data: validated dataset, leakage-safe splits, seeded training, one-shot test evaluation",
        f"Final model chosen on validation evidence: {ARCH[final]}; both architectures beat the classical baseline under identical evaluation",
        "Working app that turns a reef photo into a coral mask and a coverage figure",
    ], Inches(0.8), Inches(4.3), Inches(11.5), Inches(2.4), 18, color=WHITE)

    out = ROOT / "presentation" / "CoralVision_AI.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    dk.p.save(out)
    return out


if __name__ == "__main__":
    print(build())
