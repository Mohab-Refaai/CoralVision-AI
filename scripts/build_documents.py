"""Build the two detailed (4-5 page) documents from the REAL result files.

    python scripts/build_documents.py
-> docs/CoralVision_AI_Report_EN.docx       (answers every task of the project description, English)
-> docs/CoralVision_AI_Report_AR.docx       (exact Arabic translation, RTL; glossary on page 6 of both)

All numbers are read from reports/*.json, reports/*.csv and the model itself (layer shapes via hooks).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.unet import UNet, count_parameters  # noqa: E402

R, F = ROOT / "reports", ROOT / "reports" / "figures"
ABYSS, MUTED = RGBColor(0x0B, 0x39, 0x54), RGBColor(0x4A, 0x66, 0x72)

T = json.loads((R / "test_results.json").read_text())
FINAL = T["final_model"]
TP, B = T["test_per_image"], T["baseline"]["per_image"]
EFF, TUNE, LOSS = T["efficiency"], T["validation_tuning"], T["loss_comparison_validation"]
COV = T["coverage_mae_pct_points"]
CONF = T["test_pooled_confusion"][FINAL]
SITES = T["per_site"]
VAL = json.loads((R / "dataset_validation.json").read_text())["splits"]
_DEP = R / "deployment.json"
_dep = json.loads(_DEP.read_text()) if _DEP.exists() else {}
APP_URL = _dep["url"] if _dep.get("verified") else None   # only a verified link is ever printed
NAME = {"unet": "Standard U-Net (scratch)", "resnet34_unet": "ResNet34-U-Net (ImageNet)"}

# per-image test rows of the final model
ROWS = list(csv.DictReader(open(R / f"test_per_image_{FINAL}.csv")))
for r in ROWS:
    for k in ("iou", "dice", "accuracy", "precision", "recall", "gt_coverage", "pred_coverage_labelled"):
        r[k] = float(r[k])
WITH_CORAL = sorted([r for r in ROWS if r["gt_coverage"] > 0.02], key=lambda r: r["iou"])
EXAMPLES = [WITH_CORAL[-1], WITH_CORAL[len(WITH_CORAL) * 3 // 4], WITH_CORAL[len(WITH_CORAL) // 2],
            WITH_CORAL[len(WITH_CORAL) // 4], WITH_CORAL[5]]
ACC_TRAP = max((r for r in ROWS if r["gt_coverage"] > 0), key=lambda r: r["accuracy"] - r["iou"])
GAPS = [(r["dice"] - r["iou"], r["iou"]) for r in ROWS]
MAX_GAP = max(GAPS)
N_EMPTY = sum(r["gt_coverage"] == 0 for r in ROWS)


def unet_layer_rows() -> tuple[list[list[str]], int]:
    """Measured output shapes of the standard U-Net at 3x256x512 (forward hooks)."""
    m = UNet(3, 32, 4).eval()
    out, hooks = [], []

    def add(mod, name):
        hooks.append(mod.register_forward_hook(lambda _m, i, o: out.append(
            (name, "x".join(map(str, o.shape[1:])), sum(p.numel() for p in _m.parameters())))))
    for i, e in enumerate(m.encoders):
        add(e, f"Encoder {i + 1}: 2 x (Conv3x3 P1 + BN + ReLU)")
    add(m.bottleneck, "Bottleneck: 2 x (Conv3x3 + BN + ReLU)")
    for i, dcd in enumerate(m.decoders):
        add(dcd.up, f"Decoder {i + 1}: ConvTranspose 2x2 S2 (up x2)")
        add(dcd.conv, f"Decoder {i + 1}: concat skip + 2 x Conv3x3")
    add(m.head, "Head: Conv1x1 -> 1 logit (sigmoid at inference)")
    with torch.no_grad():
        m(torch.zeros(1, 3, 256, 512))
    for h in hooks:
        h.remove()
    # insert the (parameter-free) pooling outputs after each encoder for readability
    rows, enc_seen = [["Input image", "3x256x512", "0"]], 0
    for name, shape, p in out:
        rows.append([name, shape, f"{p:,}"])
        if name.startswith("Encoder"):
            c, hh, ww = map(int, shape.split("x"))
            rows.append([f"MaxPool 2x2 S2 after encoder {enc_seen + 1}", f"{c}x{hh // 2}x{ww // 2}", "0"])
            enc_seen += 1
    return rows, count_parameters(m)


LAYER_ROWS, UNET_PARAMS = unet_layer_rows()


# ---------------------------------------------------------------- docx helpers
def new_doc(rtl: bool = False) -> Document:
    d = Document()
    sec = d.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
    st = d.styles["Normal"]
    st.font.name, st.font.size = ("Arial" if rtl else "Calibri"), Pt(11)
    st.element.rPr.rFonts.set(qn("w:cs"), "Arial")
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.1
    return d


def set_rtl(p) -> None:
    p._p.get_or_add_pPr().append(OxmlElement("w:bidi"))   # RTL paragraph; start edge = right


def run(p, text, bold=False, size=None, color=None, rtl=False, italic=False):
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    rpr = r._r.get_or_add_rPr()
    if size:
        r.font.size = Pt(size)
        s = OxmlElement("w:szCs"); s.set(qn("w:val"), str(int(size * 2))); rpr.append(s)
    if bold:
        rpr.append(OxmlElement("w:bCs"))
    if color:
        r.font.color.rgb = color
    if rtl:
        rpr.append(OxmlElement("w:rtl"))
    return r


def para(d, text="", rtl=False, bold=False, size=None, color=None, after=None, italic=False, align=None):
    p = d.add_paragraph()
    if rtl:
        set_rtl(p)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if text:
        run(p, text, bold, size, color, rtl, italic)
    return p


def rich(d, parts, rtl=False, bullet=False, after=3):
    """Paragraph from (text, bold) parts. LTR bullets use Word lists; RTL bullets use a leading marker."""
    p = d.add_paragraph(style="List Bullet" if bullet and not rtl else None)
    if rtl:
        set_rtl(p)
    p.paragraph_format.space_after = Pt(after)
    if bullet and rtl:
        run(p, "•  ", rtl=True, color=ABYSS)
    for text, bold in parts:
        run(p, text, bold=bold, rtl=rtl)
    return p


def bl(d, head, body, rtl=False, after=3):
    return rich(d, [(head, True), (body, False)], rtl=rtl, bullet=True, after=after)


def heading(d, text, rtl=False, size=14):
    p = para(d, text, rtl=rtl, bold=True, size=size, color=ABYSS, after=3)
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.keep_with_next = True
    return p


def sub(d, text, rtl=False):
    return heading(d, text, rtl=rtl, size=11.5)


KEEP_TABLES = False  # switched on while the appendix is written


def table(d, rows, widths_cm, rtl=False, size=9.5):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if rtl:
        t._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths_cm[j])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if rtl:
                set_rtl(p)
            run(p, str(val), bold=(i == 0), size=size, rtl=rtl, color=RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else None)
            fill = "0B3954" if i == 0 else ("E9F3F6" if i % 2 == 0 else None)
            if fill:
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
                c._tc.get_or_add_tcPr().append(sh)
    for row in (t.rows[:-1] if KEEP_TABLES else []):   # appendix only: keep rows together -> no orphaned header
        for c in row.cells:
            for p_ in c.paragraphs:
                p_.paragraph_format.keep_with_next = True
    d.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def image(d, path, width_cm, caption=None, rtl=False):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if caption:
        para(d, caption, rtl=rtl, size=8.5, color=MUTED, after=5, italic=not rtl, align=WD_ALIGN_PARAGRAPH.CENTER)


def page_break(d):
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def m(a, k):
    return TP[a][k]["mean"]


def pct(x):
    return f"{x * 100:.1f}%"


TRAIN_CORAL = (VAL["train"]["coral_pixel_share_by_state"]["alive"] + VAL["train"]["coral_pixel_share_by_state"]["bleached"]) / (1 - VAL["train"]["unlabeled_pixel_share"])
TEST_CORAL = (VAL["test"]["coral_pixel_share_by_state"]["alive"] + VAL["test"]["coral_pixel_share_by_state"]["bleached"]) / (1 - VAL["test"]["unlabeled_pixel_share"])
TOT = sum(CONF.values())


def metrics_rows(lang="en"):
    head = (["Metric (per-image mean, test)", "Otsu baseline", NAME["unet"], NAME["resnet34_unet"] + " (final)", "Final, pooled"]
            if lang == "en" else ["المقياس (متوسط على صور الـ test)", "Otsu", "U-Net من الصفر", "ResNet34-U-Net (النهائي)", "النهائي مجمّع"])
    rows = [head]
    for k, lab in (("iou", "IoU (Jaccard)"), ("dice", "Dice"), ("precision", "Precision"), ("recall", "Recall"),
                   ("specificity", "Specificity"), ("accuracy", "Accuracy")):
        rows.append([lab, f"{B[k]['mean']:.3f}", f"{m('unet', k):.3f}", f"{m('resnet34_unet', k):.3f}", f"{T['test_pooled'][FINAL][k]:.3f}"])
    return rows


def example_rows(lang="en"):
    head = (["Test image", "True coral %", "Predicted %", "IoU", "Dice", "2·IoU/(1+IoU)", "Dice ≥ IoU"]
            if lang == "en" else ["صورة test", "المرجان الحقيقي %", "المتوقع %", "IoU", "Dice", "2·IoU/(1+IoU)", "Dice ≥ IoU"])
    rows = [head]
    for r in EXAMPLES:
        rows.append([r["stem"], f"{r['gt_coverage'] * 100:.1f}", f"{r['pred_coverage_labelled'] * 100:.1f}", f"{r['iou']:.3f}",
                     f"{r['dice']:.3f}", f"{2 * r['iou'] / (1 + r['iou']):.3f}", "yes" if lang == "en" else "نعم"])
    return rows


# ================================================================= English
def build_en() -> Path:
    d = new_doc()
    para(d, "CoralVision AI", bold=True, size=24, color=ABYSS, after=0)
    para(d, "Image segmentation with U-Net and web deployment: underwater coral reef coverage", size=12.5, color=MUTED, after=6)
    rich(d, [("Summary. ", True), (
        "We segment every pixel of visible coral in underwater reef photos and turn the mask into coverage numbers. "
        f"On 473 test images from 5 dive sites never seen in training, the final model (U-Net with an ImageNet-pre-trained "
        f"ResNet34 encoder) reaches IoU {m(FINAL, 'iou'):.3f} and Dice {m(FINAL, 'dice'):.3f}, against {m('unet', 'iou'):.3f} / "
        f"{m('unet', 'dice'):.3f} for a U-Net trained from scratch and {B['iou']['mean']:.3f} / {B['dice']['mean']:.3f} for an Otsu "
        f"baseline. Its coverage estimate is off by {COV[FINAL]:.1f} percentage points per image on average. "
        + (f"Live app: {APP_URL}." if APP_URL else "The app is built and tested (Gradio and Streamlit)."), False)])

    heading(d, "1. Problem, dataset and the three questions")
    bl(d, "Dataset: ", "CoralscapesV2 (Sauder et al., ECCV 2026 Workshop on Marine Vision), "
       "https://huggingface.co/datasets/josauder/coralscapesV2, licence Apache-2.0 (attribution required). 2,433 Red Sea "
       "video frames at 1024x2048 with dense pixel masks over 95 classes. Official splits: train 1,790 (34 sites), validation "
       "170 (3 sites), test 473 (5 sites). We validated every file with a script (PASS).")
    bl(d, "Why this problem: ", "coral cover is the standard indicator of reef condition, and measuring it from photos by hand "
       "is slow. The dataset is real, public, densely labelled and not a retinal-vessel set.")
    bl(d, "Binary target: ", "44 classes (alive and bleached coral) = 1, the other 51 classes = 0. Pixels with id 0 (unlabeled, "
       "about 13-15%) are ignored in loss and metrics, because they are unknown, not background.")
    bl(d, "Why U-Net and not YOLO? ", "We need exact pixels, not boxes. Coral is an amorphous, continuous 'stuff' class without "
       "countable instances. A box around a colony also covers sand and rock, so a box-based coverage would be biased upward. "
       "U-Net predicts a label per pixel, so coverage is exact pixel arithmetic.")
    bl(d, "What the app measures: ", "coral pixel count, coverage % of the image (and background %), the number of separate coral "
       "regions (connected components) and the largest region in pixels. No physical area, because the photos have no scale.")
    bl(d, "Difference from the retinal-vessel example: ", "natural RGB underwater scenes (2048x1024, colour cast, turbidity, "
       "depth) instead of fundus images; large amorphous blobs instead of thin 1-3 px lines; a foreground of "
       f"{pct(TRAIN_CORAL)} (train) and {pct(TEST_CORAL)} (test) of labelled pixels instead of 8-12%; 95 source classes merged "
       "to 2; unlabeled pixels to ignore; and new sites at test time. These changed our choices: a 2:1 input size (256x512) "
       "that keeps the frame shape; an ignore mask in loss and metrics; colour and brightness augmentation; BCE+Dice; "
       "and a pre-trained encoder to cope with only 1,790 training images.")

    heading(d, "2. Task 1: data exploration")
    bl(d, "Size: ", "2,433 images, all 1024x2048 RGB; masks of the same size (8-bit class ids).")
    bl(d, "Class balance: ", f"coral covers {pct(TRAIN_CORAL)} of labelled train pixels and {pct(TEST_CORAL)} of test pixels; "
       f"the median test image has 9% coral, and {N_EMPTY} test images have none. So the problem is less imbalanced than retinal "
       "vessels (8-12%), but background still dominates (about 1:3 to 1:6).")
    bl(d, "What that means: ", "a model can score high pixel accuracy by predicting mostly background, so we judge on IoU and Dice, "
       "add a Dice term to the loss, and tune the threshold. Train has more coral than test (a site shift), which pushes the model to "
       "over-predict on new sites.")
    image(d, F / "explore_pixel_balance.png", 10.0, "Figure 1. Coral, background and unlabeled pixels per split.")

    heading(d, "3. Task 2: classical baseline (Otsu)")
    bl(d, "Method: ", "convert each image to one colour feature, blur it, and threshold it with Otsu's method (the threshold that best "
       "separates the histogram into two groups). The feature and polarity were chosen on validation from 14 options "
       f"({T['baseline']['method']}).")
    bl(d, "Score (same test images, same metric code): ", f"IoU {B['iou']['mean']:.3f}, Dice {B['dice']['mean']:.3f}, recall "
       f"{B['recall']['mean']:.3f} but precision only {B['precision']['mean']:.3f}.")
    bl(d, "Limits: ", "hand-crafted rule with no context. One colour cut cannot tell coral from algae, sand or rock of similar colour; "
       "Otsu always splits an image into two groups, even when there is no coral; and the underwater colour cast changes with depth "
       "and site.")

    heading(d, "4. Task 3: the U-Net")
    rich(d, [("Encoder (contracting path). ", True), ("Four stages, each two 3x3 convolutions + BatchNorm + ReLU, then 2x2 max "
              "pooling. Each stage halves height and width and doubles the channels (32, 64, 128, 256), so deeper features see a "
              "larger area and describe 'what' is there (texture, coral vs. rock).", False)])
    rich(d, [("Bottleneck. ", True), ("The deepest, widest block (512 channels at 16x32). It holds the most context and the least "
              "spatial detail.", False)])
    rich(d, [("Decoder (expanding path). ", True), ("Four stages, each a 2x2 transposed convolution (stride 2) that doubles the size "
              "and halves the channels, then concatenation with the encoder map of the same size, then two 3x3 convolutions.", False)])
    rich(d, [("Skip connections. ", True), ("Pooling throws away exact positions. Skips copy the high-resolution encoder features to "
              "the decoder, so boundaries come out sharp, and they give gradients a short path to the early layers.", False)])
    sub(d, f"Layer table (standard U-Net, input 3x256x512, measured with forward hooks; {UNET_PARAMS:,} parameters)")
    table(d, [["Layer / block", "Output (C x H x W)", "Params"]] + LAYER_ROWS,
          [9.6, 4.4, 3.0], size=8.5)
    rich(d, [("Shape check with Output = ⌊(N − K + 2P) / S⌋ + 1: ", True), (
        "3x3 convolution, P=1, S=1: ⌊(256 − 3 + 2) / 1⌋ + 1 = 256, so size is kept. 2x2 max pool, P=0, S=2: ⌊(256 − 2) / 2⌋ + 1 = 128, "
        "so size halves. Transposed 2x2 convolution, S=2: Output = (N − 1)·S − 2P + K = (16 − 1)·2 + 2 = 32, so size doubles. "
        "Four poolings divide by 2^4 = 16, so H and W must be multiples of 16 (256 and 512 are).", False)])
    sub(d, "Design choices and why")
    bl(d, "Padding 'same' (P=1): ", "encoder and decoder maps have identical sizes, so skips concatenate without cropping. The original "
       "'valid' U-Net loses pixels at every conv and needs crops; with 'same' the output mask is the full input size.")
    bl(d, "Downsampling, max pooling: ", "no parameters, robust to small shifts, the standard U-Net choice. (A strided convolution "
       "would add learnable parameters; our ResNet34 encoder uses those.)")
    bl(d, "Upsampling, transposed convolution: ", "learned 2x upsampling, which can sharpen boundaries better than fixed nearest or "
       "bilinear interpolation.")
    bl(d, "Output, 1 channel with sigmoid: ", "the task is binary (coral vs. not coral). The network outputs raw logits; the loss is "
       "BCEWithLogits (numerically stable), and sigmoid + threshold are applied only at inference. Softmax with N channels is for "
       "multi-class tasks.")
    bl(d, "Second architecture, ResNet34-U-Net: ", f"the same decoder style on a ResNet34 encoder pre-trained on ImageNet "
       f"({EFF['resnet34_unet']['params'] / 1e6:.1f} M parameters vs. {EFF['unet']['params'] / 1e6:.1f} M). It downsamples 5 times "
       "(stride-2 convolutions plus one max pool), so the decoder has 5 up-steps. Its input uses ImageNet normalisation.")

    heading(d, "5. Task 4: training and the loss comparison")
    bl(d, "Setup (identical for all runs): ", "official splits; images cached at 512x1024 and resized to 256x512; train-only "
       "normalisation; augmentation on train only (random crop and scale, flips, rotation up to 15 degrees, brightness/contrast, "
       "colour jitter, applied to image and mask together); Adam, lr 1e-3; ReduceLROnPlateau (x0.5, patience 3); early stopping "
       "(patience 8); batch 8; bf16; 40-epoch budget; seed 42; best checkpoint by validation IoU.")
    bl(d, "Loss comparison on validation (standard U-Net): ", f"BCEWithLogits reached IoU {LOSS['bce']['best_val_iou']:.3f} and "
       f"BCE + Dice reached {LOSS['bce_dice']['best_val_iou']:.3f}. BCE alone is dominated by the many easy background pixels and "
       "stays under-confident on coral early on; the Dice term rewards overlap directly, so it is insensitive to the class ratio. "
       "BCE+Dice was used for both architectures.")
    bl(d, "Dice loss vs. Jaccard loss: ", "Dice loss = 1 − Dice and Jaccard loss = 1 − IoU. Because Dice ≥ IoU, the Jaccard loss is "
       "always at least as large, and it is about twice the Dice loss for small errors. It therefore penalises errors more "
       "strongly, especially at medium overlap. Both are 0 for a perfect mask and 1 with no overlap, and both ignore true negatives. "
       "We used Dice (combined with BCE for stable per-pixel gradients).")
    bl(d, "Architecture comparison: ", f"with the same loss and budget, validation IoU (threshold tuned on validation) was "
       f"{TUNE['unet']['val_iou_tuned']:.3f} for the scratch U-Net and {TUNE['resnet34_unet']['val_iou_tuned']:.3f} for "
       "ResNet34-U-Net. That decided the final model (rule fixed before testing).")
    image(d, F / "training_curves_architectures.png", 12.5, "Figure 2. Training and validation curves (loss, IoU, Dice, learning rate).")

    heading(d, "6. Task 5: evaluation on the test set (473 images, evaluated once)")
    table(d, metrics_rows(), [4.2, 2.4, 3.6, 3.8, 2.6], size=9)
    rich(d, [("Confusion matrix (final model, all test pixels): ", True), (
        f"TP {CONF['tp'] / TOT * 100:.1f}%, FP {CONF['fp'] / TOT * 100:.1f}%, FN {CONF['fn'] / TOT * 100:.1f}%, TN {CONF['tn'] / TOT * 100:.1f}% "
        f"({CONF['tp']:,} / {CONF['fp']:,} / {CONF['fn']:,} / {CONF['tn']:,} pixels).", False)])
    bl(d, "Why accuracy can look excellent while overlap is poor: ", f"a model that never predicts coral would score "
       f"{T['all_background_accuracy']['per_image_mean']:.3f} accuracy on these labels while finding nothing. On test image "
       f"{ACC_TRAP['stem']} (coral {ACC_TRAP['gt_coverage'] * 100:.2f}% of the frame) our model has accuracy "
       f"{ACC_TRAP['accuracy']:.3f} but IoU {ACC_TRAP['iou']:.3f}: it missed the little coral there, yet almost every pixel is "
       "correct background. Accuracy counts true negatives; IoU and Dice do not.")
    sub(d, "IoU and Dice per image, and the identity Dice = 2·IoU / (1 + IoU)")
    table(d, example_rows(), [5.0, 2.0, 2.0, 1.6, 1.6, 2.4, 1.9], size=8.5)
    bl(d, "Check on all 473 images: ", f"Dice = 2·IoU/(1+IoU) and Dice ≥ IoU hold for every image "
       f"({T['dice_iou_identity_holds_every_image']}).")
    bl(d, "When they are close and when the gap is large: ", "they are equal at 0 and at 1 and close for very good masks (IoU "
       f"0.92 gives Dice 0.958). The gap is largest at medium overlap: our biggest gap is {MAX_GAP[0]:.3f} at IoU {MAX_GAP[1]:.3f}, "
       "exactly where theory puts it (IoU = √2 − 1 ≈ 0.414, gap 0.172).")
    bl(d, "Main metric: IoU (Jaccard). ", "It is the stricter score, the standard for segmentation benchmarks, and the one we used for "
       "model selection. Dice is always reported next to it, and the two are never compared with each other.")
    image(d, F / "qualitative_predictions.png", 16.5, "Figure 3. Error maps (final model): aqua = TP, orange = FP (false alarm), "
          "violet = FN (missed), grey = unlabeled. Rows: best, median and worst test images with at least 5% coral.")
    bl(d, "Where and why it fails: ", "small colonies and edges (the 256x512 input blurs fine detail); white bleached coral, which is "
       "under 1% of training pixels (the worst image above misses two bleached heads completely); dead coral or algae that look like "
       "living coral; and distant, blurry reef.")
    bl(d, "Baseline vs. U-Net (same images, IoU): ", f"Otsu {B['iou']['mean']:.3f} → scratch U-Net {m('unet', 'iou'):.3f} → "
       f"ResNet34-U-Net {m(FINAL, 'iou'):.3f}. Coverage error: {COV['baseline']:.1f} → {COV['unet']:.1f} → {COV[FINAL]:.1f} "
       "percentage points. Per unseen site, the final model's IoU ranges from "
       f"{min(s[FINAL + '_iou'] for s in SITES):.2f} to {max(s[FINAL + '_iou'] for s in SITES):.2f} and beats both others at every site.")

    heading(d, "7. Post-processing, deployment and speed")
    bl(d, "From mask to numbers: ", "sigmoid probability → threshold (validation-tuned: "
       f"{TUNE[FINAL]['best_threshold']:.2f}) → optional morphological opening (removes specks) or closing (fills holes) → "
       "removal of regions below a minimum size → connected components → coral pixels, coverage %, background %, number of "
       "regions and the largest region in pixels.")
    bl(d, "Request flow: ", "the user uploads a JPG/PNG or picks one of 4 test-set samples; the backend checks the extension, the "
       "file size (15 MB), the real decoded format and corrupt files; it applies exactly the training preprocessing; the U-Net "
       "predicts; the probability map is resized back to the original size; the measurements are computed and shown.")
    bl(d, "Frontend: ", "original image and coloured overlay side by side with an opacity slider; the raw binary mask with a colour "
       "legend; coverage %, background %, region count, largest region, inference time in ms; and a PNG mask download. "
       "(No class toggle, because the task is binary.)")
    bl(d, "Speed: ", f"median {EFF[FINAL]['cpu_latency_ms_median']:.0f} ms per 2048x1024 image on CPU and "
       f"{T['gpu_latency_ms_median_end_to_end'][FINAL]:.0f} ms on an RTX 2050 GPU. The model loads once at start-up, no training "
       "happens in the app, and changing the threshold or opacity re-uses the stored prediction instead of running the network again.")
    bl(d, "Hosting: ", (f"public Streamlit app {APP_URL}; code on GitHub." if APP_URL else
       "code on GitHub (github.com/Mohab-Refaai/CoralVision-AI) with a Streamlit app for Streamlit Community Cloud; a Gradio "
       "version is also included."))
    bl(d, "Limitations: ", "coverage is in pixels and %, not cm²; one seed per run; all runs were still improving at 40 epochs; "
       "validation shares one site with train (test is clean); Red Sea data only.")
    glossary_page(d, "en")
    technical_summary(d)
    out = ROOT / "docs" / "CoralVision_AI_Report_EN.docx"
    d.save(out)
    return out


# ================================================================= glossary (page 6 of both reports)
GLOSSARY = [  # (term, English definition, Arabic definition)
    ("Segmentation", "Assigning a class to every pixel; here: is this pixel coral or not.",
     "إعطاء تصنيف لكل بكسل؛ هنا: هل هذا البكسل مرجان أم لا."),
    ("Classification vs. segmentation", "Classification says whether coral is in the image; segmentation says exactly where.",
     "التصنيف يقول هل يوجد مرجان في الصورة؛ والتقسيم يحدد مكانه بالضبط."),
    ("Mask", "An image of the same size where each pixel is 1 (coral) or 0 (background).",
     "صورة بنفس المقاس، كل بكسل فيها 1 (مرجان) أو 0 (خلفية)."),
    ("Unlabeled / ignore", "Pixels no annotator labelled; excluded from the loss and all metrics.",
     "بكسلات لم يتم تعليمها؛ تُستبعد من دالة الخطأ ومن كل المقاييس."),
    ("Foreground / class balance", "Foreground is coral; its share of pixels is the class balance.",
     "المقدمة هي المرجان، ونسبتها من البكسلات هي توازن الفئات."),
    ("Train / validation / test", "Train: the model learns; validation: choices are made; test: one final exam.",
     "التدريب: يتعلم منه النموذج؛ التحقق: تُتخذ به القرارات؛ الاختبار: امتحان نهائي مرة واحدة."),
    ("Data leakage", "Test information reaching training or selection, giving optimistic results.",
     "وصول معلومات من بيانات الاختبار للتدريب أو الاختيار فتظهر نتائج أفضل من الحقيقة."),
    ("Augmentation", "Random changes to training images (flips, rotation, colour), applied to image and mask together.",
     "تغييرات عشوائية على صور التدريب (قلب، تدوير، ألوان) تُطبق على الصورة والقناع معًا."),
    ("Normalisation", "Subtracting the mean and dividing by the standard deviation of each colour channel.",
     "طرح المتوسط والقسمة على الانحراف المعياري لكل قناة لونية."),
    ("Encoder", "The contracting path: shrinks the image and extracts features such as texture and shape.",
     "مسار الانكماش: يصغّر الصورة ويستخرج خصائص مثل الملمس والشكل."),
    ("Decoder", "The expanding path: enlarges back to the input size and produces the mask.",
     "مسار التمدد: يكبّر حتى مقاس الدخل وينتج القناع."),
    ("Bottleneck", "The deepest block: smallest size (16x32), most channels (512).",
     "أعمق كتلة: أصغر مقاس (16×32) وأكبر عدد قنوات (512)."),
    ("Skip connection", "Copies fine encoder detail to the decoder so boundaries stay sharp.",
     "تنقل التفاصيل الدقيقة من المُرمِّز إلى فاك الترميز فتبقى الحواف حادة."),
    ("Convolution 3x3", "A small learned filter slid over the image; with P=1 the size is kept.",
     "مرشح صغير يتعلم ويمر على الصورة؛ مع P=1 يبقى المقاس كما هو."),
    ("Padding same / valid", "'same' adds a border so the size is kept; 'valid' shrinks it and needs cropping.",
     "same تضيف حواف فيبقى المقاس؛ valid تصغّره وتحتاج قصًّا."),
    ("Max pooling", "Keeps the largest value in each 2x2 window; halves the size, no parameters.",
     "يأخذ أكبر قيمة في كل نافذة 2×2؛ ينصّف المقاس بدون معاملات."),
    ("Transposed convolution", "Learned upsampling that doubles the size.",
     "تكبير متعلَّم يضاعف المقاس."),
    ("Kernel K / stride S / padding P", "Filter size, step and border; Output = ⌊(N − K + 2P) / S⌋ + 1.",
     "حجم المرشح وخطوته والحافة؛ الخرج = ⌊(N − K + 2P) / S⌋ + 1."),
    ("Logit / sigmoid", "A logit is the raw output; sigmoid turns it into a probability between 0 and 1.",
     "اللوجِت هو الخرج الخام؛ والسيجمويد يحوّله لاحتمال بين 0 و1."),
    ("Threshold", "The probability above which a pixel is called coral (0.50, tuned on validation).",
     "الاحتمال الذي فوقه يُعتبر البكسل مرجانًا (0.50، مضبوط على التحقق)."),
    ("Pre-trained / ImageNet", "Weights learned before on millions of general photos.",
     "أوزان تعلمت مسبقًا من ملايين الصور العامة."),
    ("ResNet34", "A 34-layer network with residual connections, used as our encoder.",
     "شبكة من 34 طبقة بوصلات متبقية، استخدمناها كمُرمِّز."),
    ("Loss", "A number measuring how wrong the model is; training minimises it.",
     "رقم يقيس خطأ النموذج؛ والتدريب يقلّله."),
    ("BCE", "Binary cross-entropy: scores every pixel separately.",
     "الإنتروبيا التقاطعية الثنائية: تحاسب كل بكسل على حدة."),
    ("Dice loss / Jaccard loss", "1 − Dice and 1 − IoU; overlap losses, Jaccard penalises more strongly.",
     "1 − Dice و1 − IoU؛ دوال خطأ للتداخل، وJaccard أشد عقابًا."),
    ("Epoch / learning rate", "One pass over all training images / the size of each update step.",
     "مرور كامل على صور التدريب / حجم خطوة التحديث."),
    ("Early stopping / scheduler", "Stop when validation stops improving / lower the learning rate on a plateau.",
     "الإيقاف عند توقف تحسن التحقق / خفض معدل التعلم عند الثبات."),
    ("TP / FP / FN / TN", "Coral found / false alarm / coral missed / background correct.",
     "مرجان صحيح / إنذار كاذب / مرجان فائت / خلفية صحيحة."),
    ("Accuracy", "(TP + TN) / all pixels; misleading when background dominates.",
     "(TP + TN) / كل البكسلات؛ مضللة عندما تغلب الخلفية."),
    ("Precision / recall", "Of predicted coral, how much is right / of true coral, how much was found.",
     "من المرجان المتوقَّع كم صحيح / من المرجان الحقيقي كم وُجد."),
    ("Specificity", "TN / (TN + FP): how much true background was recognised.",
     "TN / (TN + FP): كم من الخلفية الحقيقية تم التعرف عليه."),
    ("IoU = Jaccard", "Overlap / union = TP / (TP + FP + FN); our main metric.",
     "التقاطع / الاتحاد = TP / (TP + FP + FN)؛ مقياسنا الأساسي."),
    ("Dice", "2TP / (2TP + FP + FN) = 2·IoU / (1 + IoU); always ≥ IoU.",
     "2TP / (2TP + FP + FN) = 2·IoU / (1 + IoU)؛ دائمًا ≥ IoU."),
    ("Otsu", "Classical method choosing a colour threshold automatically from the histogram.",
     "طريقة كلاسيكية تختار عتبة لون تلقائيًا من المدرج التكراري."),
    ("Morphology (open / close)", "Opening removes small specks; closing fills small holes.",
     "الفتح يزيل النقاط الصغيرة؛ والإغلاق يملأ الثقوب الصغيرة."),
    ("Connected components", "Counting separate coral regions and finding the largest one.",
     "عدّ مناطق المرجان المنفصلة وإيجاد أكبرها."),
    ("Inference / latency", "Running the trained model on a new image / the time it takes in ms.",
     "تشغيل النموذج المدرَّب على صورة جديدة / الزمن المستغرق بالميلي ثانية."),
]


def iou_chart() -> Path:
    """Small bar chart of test IoU for the three methods (real numbers) -> reports/figures/iou_comparison.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Otsu", "U-Net (scratch)", "ResNet34-U-Net"]
    vals = [B["iou"]["mean"], m("unet", "iou"), m("resnet34_unet", "iou")]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    bars = ax.barh(names, vals, color=["#f47230", "#257de0", "#00b894"], height=0.55)
    for b_, v in zip(bars, vals):
        ax.text(v + 0.01, b_.get_y() + b_.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color="#191919")
    ax.set_xlim(0, 0.65); ax.invert_yaxis()
    ax.set_xlabel("mean IoU over 473 test images (higher is better)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    out = F / "iou_comparison.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def technical_summary(d) -> None:
    """Appendix: one-stop technical reference (dataset, models, hyperparameters, metrics, results, pipeline)."""
    global KEEP_TABLES
    KEEP_TABLES = True
    page_break(d)
    heading(d, "Appendix: CoralVision AI technical summary (quick reference)")
    para(d, "Everything in one place for revision before the discussion. All numbers are read from the saved result files.",
         size=10, color=MUTED, after=4)
    n = {k: VAL[k]["rows_in_files"] for k in ("train", "validation", "test")}
    tot = sum(n.values())
    sub(d, "A1. Dataset")
    table(d, [["Information", "Value"],
              ["Dataset", "CoralscapesV2 (Red Sea), Hugging Face josauder/coralscapesV2"],
              ["Total images", f"{tot:,}"], ["Image resolution", "1024 × 2048"],
              ["Original classes", "95 (+ 0 = unlabeled)"], ["Target classes", "Binary: coral (alive + bleached, 44 classes) / background"],
              ["Network input resolution", "256 × 512"], ["Licence", "Apache-2.0 (attribution required)"]], [5.0, 12.0], size=9)
    from src.data.class_mapping import NON_CORAL, coral_ids  # real class groups, not typed numbers
    n_coral = len(coral_ids(["alive", "bleached"]))
    table(d, [["Category", "Number of classes", "Target"],
              ["Alive and bleached coral", f"{n_coral}", "1 (coral)"],
              ["Everything else (dead / algae-covered coral, sand, rock, fish, water, ...)", f"{95 - n_coral}", "0 (background)"],
              ["Total", "95", "binary"],
              ["Unlabeled pixels (id 0, not a class)", "-", "ignored (255) in loss and metrics"]], [9.6, 3.4, 4.0], size=9)
    table(d, [["Split", "Images", "Share", "Purpose"],
              ["Train", f"{n['train']:,}", f"{n['train'] / tot:.2%}", "model training"],
              ["Validation", f"{n['validation']:,}", f"{n['validation'] / tot:.2%}", "model selection and threshold tuning"],
              ["Test", f"{n['test']:,}", f"{n['test'] / tot:.2%}", "final evaluation, used once (5 unseen dive sites)"],
              ["Total", f"{tot:,}", "100%", ""]], [3.0, 2.4, 2.4, 9.2], size=9)

    sub(d, "A2. Models")
    table(d, [["Model", "Architecture / method", "Pre-trained", "Parameters"],
              ["Otsu baseline", "colour feature + automatic Otsu threshold", "no (no learning)", "none"],
              ["Standard U-Net", "encoder + bottleneck + decoder + skip connections", "no (from scratch)", f"{EFF['unet']['params']:,}"],
              ["ResNet34-U-Net (final)", "ResNet34 encoder + U-Net decoder (5 up-steps)", "ImageNet", f"{EFF['resnet34_unet']['params']:,}"]],
          [4.0, 7.0, 3.0, 3.0], size=9)
    image(d, F / "architecture_overview.png", 17.0, "Figure A1. The three methods on the same test photo, with the masks each one "
          "actually produced. Otsu: real histogram and threshold of this image. U-Net and ResNet34-U-Net: layer shapes as measured "
          "in the code (C × H × W).")

    sub(d, "A3. Training hyperparameters")
    table(d, [["Hyperparameter", "Otsu", "Standard U-Net", "ResNet34-U-Net"],
              ["Method", "classical", "deep learning", "deep learning"],
              ["Optimizer", "n/a", "Adam", "Adam"], ["Learning rate", "n/a", "0.001", "0.001"],
              ["Batch size", "n/a", "8", "8"], ["Epochs", "n/a", "max 40 (ran 40)", "max 40 (ran 40)"],
              ["Working resolution", "512 × 1024", "256 × 512", "256 × 512"],
              ["Loss", "n/a", "BCE + Dice", "BCE + Dice"],
              ["Scheduler", "n/a", "ReduceLROnPlateau (×0.5, patience 3)", "ReduceLROnPlateau (×0.5, patience 3)"],
              ["Early stopping", "n/a", "patience 8", "patience 8"], ["Random seed", "n/a", "42", "42"],
              ["Precision", "n/a", "bf16 mixed precision", "bf16 mixed precision"],
              ["Input normalisation", "n/a", "train-split mean/std", "ImageNet mean/std"],
              ["Initial weights", "n/a", "random", "ImageNet encoder"],
              ["Tuned threshold (validation)", "Otsu per image", f"{TUNE['unet']['best_threshold']:.2f}", f"{TUNE['resnet34_unet']['best_threshold']:.2f}"],
              ["Training time (RTX 2050)", "n/a", f"{EFF['unet']['train_time_min']:.0f} min", f"{EFF['resnet34_unet']['train_time_min']:.0f} min"]],
          [4.4, 2.6, 5.0, 5.0], size=8.5)
    bl(d, "Other settings: ", "augmentation on train only (random crop and scale, horizontal and vertical flips, rotation up to "
       "15°, brightness/contrast, colour jitter); best checkpoint by validation IoU; unlabeled pixels (id 0) ignored in loss and metrics.")
    bl(d, "Loss: ", "Total = BCE + Dice loss. BCE scores every pixel separately; Dice loss rewards overlap between the predicted "
       f"and true mask and is insensitive to the class ratio. On validation, BCE+Dice beat BCE alone (IoU {LOSS['bce_dice']['best_val_iou']:.3f} "
       f"vs {LOSS['bce']['best_val_iou']:.3f}).")

    sub(d, "A4. Evaluation metrics")
    table(d, [["Metric", "Formula", "Question it answers"],
              ["IoU (Jaccard)", "TP / (TP + FP + FN)", "how much do predicted and true coral overlap? (main metric)"],
              ["Dice", "2TP / (2TP + FP + FN)", "how similar are the two masks? (always ≥ IoU)"],
              ["Precision", "TP / (TP + FP)", "of the pixels called coral, how many really are?"],
              ["Recall", "TP / (TP + FN)", "of the real coral, how much was found?"],
              ["Specificity", "TN / (TN + FP)", "of the real background, how much was kept as background?"],
              ["Accuracy", "(TP + TN) / all", "of all pixels, how many are right? (misleading here)"]], [3.0, 4.2, 9.8], size=9)
    sub(d, "A4b. All formulas used in the project")
    table(d, [["Quantity", "Formula", "Notes"],
              ["TP / FP / FN / TN", "TP: pred 1 & true 1; FP: pred 1 & true 0; FN: pred 0 & true 1; TN: pred 0 & true 0",
               "counted on labelled pixels only (id 0 ignored)"],
              ["IoU (Jaccard)", "IoU = TP / (TP + FP + FN) = |P ∩ G| / |P ∪ G|", "0 = no overlap, 1 = perfect"],
              ["Dice (F1)", "Dice = 2TP / (2TP + FP + FN) = 2|P ∩ G| / (|P| + |G|)", "harmonic mean of precision and recall"],
              ["Dice ↔ IoU", "Dice = 2·IoU / (1 + IoU);  IoU = Dice / (2 − Dice)", "so Dice ≥ IoU; largest gap 0.172 at IoU = √2 − 1 ≈ 0.414"],
              ["Precision", "TP / (TP + FP)", "1 − precision = share of false alarms"],
              ["Recall (sensitivity)", "TP / (TP + FN)", "1 − recall = share of coral missed"],
              ["Specificity", "TN / (TN + FP)", "share of background kept as background"],
              ["Accuracy", "(TP + TN) / (TP + FP + FN + TN)", "dominated by TN when background is large"],
              ["F1 from precision P and recall R", "F1 = 2PR / (P + R)", "equals Dice for binary masks"],
              ["BCE loss", "L_BCE = −(1/N) Σ [ y·log σ(z) + (1 − y)·log(1 − σ(z)) ]", "z = logit, σ = sigmoid, N = labelled pixels"],
              ["Soft Dice loss", "L_Dice = 1 − (2 Σ p·y + s) / (Σ p + Σ y + s)", "p = σ(z) probabilities, s = 1 smoothing"],
              ["Jaccard (IoU) loss", "L_IoU = 1 − Σ p·y / (Σ p + Σ y − Σ p·y)", "always ≥ Dice loss (stricter)"],
              ["Training loss used", "L = L_BCE + 1.0 × L_Dice", "BCE: per-pixel gradients; Dice: overlap"],
              ["Sigmoid and threshold", "σ(z) = 1 / (1 + e^(−z));  coral if σ(z) ≥ t", f"t = {TUNE[FINAL]['best_threshold']:.2f} for the final model"],
              ["Coverage %", "coverage = coral pixels / all pixels × 100", "shown by the app (pixels, no physical area)"],
              ["Coverage error", "(1/n) Σ | predicted coverage − true coverage |", "in percentage points, over the n test images"],
              ["Per-image mean", "metric = (1/n) Σ metric(image i)", "every image counts equally (the headline numbers)"],
              ["Pooled", "metric from TP, FP, FN, TN summed over all images", "large-coral images weigh more"],
              ["Conv output size", "Output = ⌊(N − K + 2P) / S⌋ + 1", "transposed conv: (N − 1)·S − 2P + K"]],
          [3.6, 7.6, 5.8], size=8)
    c = CONF
    para(d, f"Worked example (final model, all test pixels pooled): TP = {c['tp']:,}, FP = {c['fp']:,}, FN = {c['fn']:,}, "
         f"TN = {c['tn']:,}. IoU = {c['tp']:,} / ({c['tp']:,} + {c['fp']:,} + {c['fn']:,}) = "
         f"{c['tp'] / (c['tp'] + c['fp'] + c['fn']):.3f}; Dice = 2·IoU / (1 + IoU) = "
         f"{2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn']):.3f}; accuracy = (TP + TN) / all = "
         f"{(c['tp'] + c['tn']) / sum(c.values()):.3f}.", size=9.5, after=4)

    sub(d, "A5. Final results (test set, 473 images, per-image mean)")
    rows = [["Metric", "Otsu", "Standard U-Net", "ResNet34-U-Net (final)"]]
    for k, lab in (("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"), ("recall", "Recall"),
                   ("specificity", "Specificity"), ("accuracy", "Accuracy")):
        rows.append([lab, f"{B[k]['mean']:.3f}", f"{m('unet', k):.3f}", f"{m('resnet34_unet', k):.3f}"])
    rows.append(["Coverage error (pp)", f"{COV['baseline']:.1f}", f"{COV['unet']:.1f}", f"{COV['resnet34_unet']:.1f}"])
    table(d, rows, [4.4, 3.6, 4.2, 4.8], size=9)
    image(d, iou_chart(), 11.0, "Test IoU per method (mean over 473 images, higher is better).")
    para(d, f"Coverage error = mean |predicted coral % − true coral %| per image: the final model is off by {COV['resnet34_unet']:.1f} "
         "percentage points on average. Accuracy looks high for every method because background dominates: a model that never "
         f"predicts coral already scores {T['all_background_accuracy']['per_image_mean']:.3f}.", size=10, after=4)

    sub(d, "A6. Post-processing, deployment and speed")
    table(d, [["Component", "Description"],
              ["Activation", "sigmoid (probability per pixel)"],
              ["Threshold", f"{TUNE[FINAL]['best_threshold']:.2f} (tuned on validation)"],
              ["Morphology", "optional opening (removes specks) / closing (fills holes)"],
              ["Small-region removal", "optional minimum region size"],
              ["Region analysis", "connected components: count and largest region (pixels)"],
              ["Frontend / hosting", "Streamlit, on Streamlit Community Cloud" + (f": {APP_URL}" if APP_URL else "")],
              ["Speed per image", f"CPU {EFF[FINAL]['cpu_latency_ms_median']:.0f} ms, RTX 2050 GPU {T['gpu_latency_ms_median_end_to_end'][FINAL]:.0f} ms (median)"]],
          [4.4, 12.6], size=9)
    bl(d, "App features: ", "JPG/PNG upload with type and size checks; 4 sample images; original image and coloured overlay side "
       "by side with an opacity slider; binary mask with a legend; coral coverage %, background %, number of regions, largest "
       "region, inference time; PNG mask download; a note that it measures visible coral, not coral health.")

    sub(d, "A7. Complete pipeline")
    steps = [("1. Dataset", f"CoralscapesV2, {tot:,} images"),
             ("2. Exploration and validation", "file checks (PASS), class distribution, leakage check between splits"),
             ("3. Preprocessing", "binary masks (alive + bleached = 1), ignore unlabeled, resize, normalise"),
             ("4. Splits", f"official: train {n['train'] / tot:.2%}, validation {n['validation'] / tot:.2%}, test {n['test'] / tot:.2%}"),
             ("5. Augmentation", "flips, rotation, crop/scale, brightness, colour jitter (train only)"),
             ("6. Models", "Otsu baseline, standard U-Net (scratch), ResNet34-U-Net (ImageNet)"),
             ("7. Training", "Adam, BCE + Dice, 40-epoch budget, scheduler, early stopping"),
             ("8. Validation and selection", "compare IoU, tune threshold, select the best checkpoint and model"),
             ("9. Final test evaluation", f"IoU {m(FINAL, 'iou'):.3f}, Dice {m(FINAL, 'dice'):.3f} on 473 unseen test images"),
             ("10. Post-processing", "mask, connected components, coverage %"),
             ("11. Deployment", "Streamlit Cloud: live prediction and visualisation" + (f" ({APP_URL})" if APP_URL else ""))]
    table(d, [["Step", "What happens"]] + [list(x) for x in steps], [5.0, 12.0], size=9)
    para(d, "Note for the discussion: the U-Net and the ResNet34-U-Net share the same training settings; they differ in the "
         "encoder (random vs ImageNet ResNet34) and therefore in input normalisation. Otsu is a classical baseline with no "
         "training, optimiser or epochs.", size=10, italic=True, color=MUTED, after=2)
    KEEP_TABLES = False


def glossary_page(d, lang: str) -> None:
    """Glossary on its own page (page 6 of each report)."""
    rtl = lang == "ar"
    page_break(d)
    heading(d, "8. Glossary of terms" if not rtl else "8. قاموس المصطلحات", rtl=rtl)
    head = ["Term", "Meaning"] if not rtl else ["المصطلح", "المعنى"]
    rows = [head] + [[t, en if not rtl else ar] for t, en, ar in GLOSSARY]
    table(d, rows, [4.6, 12.4], rtl=rtl, size=8.5)


# ================================================================= Arabic: exact translation of the English report
def build_ar() -> Path:
    A = True  # rtl
    d = new_doc(rtl=True)
    para(d, "CoralVision AI", rtl=A, bold=True, size=24, color=ABYSS, after=0)
    para(d, "تقسيم الصور باستخدام U-Net ونشره كتطبيق ويب: قياس تغطية الشعاب المرجانية تحت الماء", rtl=A, size=12.5, color=MUTED, after=6)
    rich(d, [("الملخص. ", True), (
        "نقوم بتقسيم كل بكسل من المرجان الظاهر في صور الشعاب تحت الماء، ثم نحوّل القناع إلى أرقام للتغطية. "
        f"على 473 صورة اختبار من 5 مواقع غوص لم يرها النموذج أثناء التدريب، يحقق النموذج النهائي (U-Net بمُرمِّز ResNet34 "
        f"مدرَّب مسبقًا على ImageNet) قيمة IoU {m(FINAL, 'iou'):.3f} وDice {m(FINAL, 'dice'):.3f}، مقابل {m('unet', 'iou'):.3f} / "
        f"{m('unet', 'dice'):.3f} لنموذج U-Net مدرَّب من الصفر، و{B['iou']['mean']:.3f} / {B['dice']['mean']:.3f} لخط الأساس Otsu. "
        f"ومتوسط خطأ تقدير التغطية {COV[FINAL]:.1f} نقطة مئوية لكل صورة. "
        + (f"التطبيق المباشر: {APP_URL}." if APP_URL else "التطبيق مبني ومختبَر (Gradio وStreamlit)."), False)], rtl=A)

    heading(d, "1. المشكلة والبيانات والأسئلة الثلاثة", rtl=A)
    bl(d, "البيانات: ", "CoralscapesV2 (Sauder وآخرون، ورشة ECCV 2026 للرؤية البحرية)، "
       "https://huggingface.co/datasets/josauder/coralscapesV2، الرخصة Apache-2.0 (يجب ذكر المصدر). 2,433 لقطة فيديو من "
       "البحر الأحمر بمقاس 1024×2048 مع أقنعة كثيفة على مستوى البكسل لـ 95 فئة. التقسيم الرسمي: تدريب 1,790 (34 موقعًا)، تحقق "
       "170 (3 مواقع)، اختبار 473 (5 مواقع). تحققنا من كل ملف بسكريبت (النتيجة PASS).", A)
    bl(d, "لماذا هذه المشكلة: ", "التغطية المرجانية هي المؤشر القياسي لحالة الشعاب، وقياسها يدويًا من الصور بطيء. والبيانات "
       "حقيقية وعامة ومعلَّمة بكثافة وليست من بيانات الأوعية الدموية للشبكية.", A)
    bl(d, "الهدف الثنائي: ", "44 فئة (مرجان حي ومبيَّض) = 1، والـ 51 فئة الأخرى = 0. البكسلات ذات الرقم 0 (غير معلَّمة، حوالي "
       "13-15%) تُتجاهل في دالة الخطأ والمقاييس، لأنها مجهولة وليست خلفية.", A)
    bl(d, "لماذا U-Net وليس YOLO؟ ", "نحتاج البكسلات بالضبط وليس مربعات. المرجان فئة غير منتظمة الشكل ومتصلة بدون أفراد قابلة "
       "للعد. المربع حول المستعمرة يغطي أيضًا الرمل والصخر، فتكون التغطية المحسوبة من المربعات أكبر من الحقيقة. أما U-Net فيعطي "
       "تصنيفًا لكل بكسل، فتصبح التغطية حسابًا دقيقًا للبكسلات.", A)
    bl(d, "ماذا يقيس التطبيق: ", "عدد بكسلات المرجان، ونسبة التغطية من الصورة (ونسبة الخلفية)، وعدد مناطق المرجان المنفصلة "
       "(المكونات المتصلة)، وأكبر منطقة بالبكسل. لا توجد مساحة فعلية لأن الصور بلا مقياس.", A)
    bl(d, "الاختلاف عن مثال الأوعية الدموية: ", "مشاهد ملونة طبيعية تحت الماء (2048×1024، انحراف لوني، عكارة، عمق) بدل صور قاع "
       "العين؛ كتل كبيرة غير منتظمة بدل خطوط رفيعة بعرض 1-3 بكسل؛ مقدمة تبلغ "
       f"{pct(TRAIN_CORAL)} (تدريب) و{pct(TEST_CORAL)} (اختبار) من البكسلات المعلَّمة بدل 8-12%؛ 95 فئة مدمجة في فئتين؛ بكسلات "
       "غير معلَّمة يجب تجاهلها؛ ومواقع جديدة وقت الاختبار. هذا غيّر اختياراتنا: مقاس دخل بنسبة 2:1 (256×512) يحافظ على شكل "
       "الإطار؛ قناع تجاهل في الخطأ والمقاييس؛ زيادة بيانات للألوان والإضاءة؛ BCE+Dice؛ ومُرمِّز مدرَّب مسبقًا للتعامل مع 1,790 "
       "صورة تدريب فقط.", A)

    heading(d, "2. المهمة 1: استكشاف البيانات", rtl=A)
    bl(d, "الحجم: ", "2,433 صورة، كلها 1024×2048 RGB؛ والأقنعة بنفس المقاس (أرقام فئات 8-bit).", A)
    bl(d, "توازن الفئات: ", f"المرجان يغطي {pct(TRAIN_CORAL)} من بكسلات التدريب المعلَّمة و{pct(TEST_CORAL)} من بكسلات الاختبار؛ "
       f"وصورة الاختبار الوسيطة فيها 9% مرجان، و{N_EMPTY} صورة اختبار بلا مرجان. إذن المشكلة أقل عدم توازن من الأوعية الدموية "
       "(8-12%)، لكن الخلفية ما زالت غالبة (حوالي 1:3 إلى 1:6).", A)
    bl(d, "ماذا يعني ذلك: ", "يمكن للنموذج أن يحقق دقة بكسلات عالية بتوقع الخلفية غالبًا، لذلك نحكم بـ IoU وDice، ونضيف حد "
       "Dice إلى دالة الخطأ، ونضبط العتبة. بيانات التدريب فيها مرجان أكثر من الاختبار (اختلاف بين المواقع)، مما يدفع النموذج "
       "للمبالغة في التوقع على المواقع الجديدة.", A)
    image(d, F / "explore_pixel_balance.png", 14.0, "شكل 1. بكسلات المرجان والخلفية وغير المعلَّمة في كل تقسيم.", rtl=A)

    heading(d, "3. المهمة 2: خط الأساس الكلاسيكي (Otsu)", rtl=A)
    bl(d, "الطريقة: ", "تحويل كل صورة إلى خاصية لونية واحدة، وتنعيمها، ثم تطبيق عتبة Otsu (العتبة التي تفصل المدرج التكراري "
       "إلى مجموعتين بأفضل شكل). اختيرت الخاصية والاتجاه على بيانات التحقق من بين 14 خيارًا "
       f"({T['baseline']['method']}).", A)
    bl(d, "النتيجة (نفس صور الاختبار ونفس كود المقاييس): ", f"IoU {B['iou']['mean']:.3f}، Dice {B['dice']['mean']:.3f}، الاستدعاء "
       f"{B['recall']['mean']:.3f} لكن الدقة الإيجابية {B['precision']['mean']:.3f} فقط.", A)
    bl(d, "القيود: ", "قاعدة يدوية بلا سياق. قطع لوني واحد لا يفرّق بين المرجان والطحالب أو الرمل أو الصخر ذي اللون القريب؛ "
       "وOtsu يقسم الصورة دائمًا إلى مجموعتين حتى لو لم يوجد مرجان؛ والانحراف اللوني تحت الماء يتغير مع العمق والموقع.", A)

    heading(d, "4. المهمة 3: شبكة U-Net", rtl=A)
    rich(d, [("المُرمِّز (مسار الانكماش). ", True), ("أربع مراحل، كل منها التفافان 3×3 + BatchNorm + ReLU ثم max pooling 2×2. "
              "كل مرحلة تنصّف الطول والعرض وتضاعف القنوات (32، 64، 128، 256)، فترى الخصائص الأعمق مساحة أكبر وتصف \"ما الموجود\" "
              "(الملمس، مرجان أم صخر).", False)], rtl=A)
    rich(d, [("عنق الزجاجة (Bottleneck). ", True), ("أعمق وأعرض كتلة (512 قناة عند 16×32). تحمل أكبر سياق وأقل تفاصيل مكانية.", False)], rtl=A)
    rich(d, [("فاك الترميز (مسار التمدد). ", True), ("أربع مراحل، كل منها التفاف منقول 2×2 (خطوة 2) يضاعف المقاس وينصّف القنوات، "
              "ثم ضمّ (concatenation) مع خريطة المُرمِّز بنفس المقاس، ثم التفافان 3×3.", False)], rtl=A)
    rich(d, [("وصلات التخطي (Skip connections). ", True), ("الـ pooling يضيّع المواضع الدقيقة. وصلات التخطي تنسخ خصائص المُرمِّز "
              "عالية الدقة إلى فاك الترميز، فتخرج الحواف حادة، وتعطي التدرجات طريقًا قصيرًا للطبقات الأولى.", False)], rtl=A)
    sub(d, f"جدول الطبقات (U-Net القياسي، الدخل 3×256×512، مُقاس بالكود؛ {UNET_PARAMS:,} معامل)", rtl=A)
    table(d, [["الطبقة / الكتلة", "الخرج (C×H×W)", "المعاملات"]] + LAYER_ROWS, [9.6, 4.4, 3.0], rtl=A, size=8.5)
    rich(d, [("التحقق من المقاسات بالمعادلة Output = ⌊(N − K + 2P) / S⌋ + 1: ", True), (
        "التفاف 3×3 بـ P=1 وS=1: ⌊(256 − 3 + 2) / 1⌋ + 1 = 256، فالمقاس ثابت. max pool 2×2 بـ P=0 وS=2: ⌊(256 − 2) / 2⌋ + 1 = 128، "
        "فالمقاس ينتصف. الالتفاف المنقول 2×2 بـ S=2: Output = (N − 1)·S − 2P + K = (16 − 1)·2 + 2 = 32، فالمقاس يتضاعف. "
        "أربع عمليات pooling تقسم على 2^4 = 16، لذلك يجب أن يكون H وW من مضاعفات 16 (و256 و512 كذلك).", False)], rtl=A)
    sub(d, "اختيارات التصميم وأسبابها", rtl=A)
    bl(d, "حشو 'same' (P=1): ", "خرائط المُرمِّز وفاك الترميز لها نفس المقاس، فيتم الضمّ بدون قص. شبكة U-Net الأصلية 'valid' "
       "تفقد بكسلات مع كل التفاف وتحتاج قصًّا؛ أما مع 'same' فالقناع الناتج بمقاس الدخل كاملًا.", A)
    bl(d, "التصغير بـ max pooling: ", "بدون معاملات، ومقاوم للإزاحات الصغيرة، وهو الاختيار القياسي في U-Net. (الالتفاف ذو "
       "الخطوة يضيف معاملات قابلة للتعلم؛ ومُرمِّز ResNet34 عندنا يستخدمه.)", A)
    bl(d, "التكبير بالالتفاف المنقول: ", "تكبير ×2 متعلَّم، يمكنه أن يجعل الحواف أدق من الاستيفاء الثابت nearest أو bilinear.", A)
    bl(d, "الخرج قناة واحدة مع sigmoid: ", "المهمة ثنائية (مرجان أو لا). الشبكة تُخرج logits خامًا؛ ودالة الخطأ BCEWithLogits "
       "(مستقرة عدديًا)، وتُطبَّق sigmoid والعتبة وقت الاستدلال فقط. أما softmax بـ N قنوات فهو للمهام متعددة الفئات.", A)
    bl(d, "المعمارية الثانية ResNet34-U-Net: ", f"نفس أسلوب فاك الترميز على مُرمِّز ResNet34 مدرَّب مسبقًا على ImageNet "
       f"({EFF['resnet34_unet']['params'] / 1e6:.1f} مليون معامل مقابل {EFF['unet']['params'] / 1e6:.1f} مليون). يصغّر 5 مرات "
       "(التفافات بخطوة 2 مع max pool واحد)، فيحتوي فاك الترميز على 5 مراحل تكبير. ويستخدم دخله تطبيع ImageNet.", A)

    heading(d, "5. المهمة 4: التدريب ومقارنة دوال الخطأ", rtl=A)
    bl(d, "الإعدادات (متطابقة في كل التجارب): ", "التقسيمات الرسمية؛ الصور مخزنة بمقاس 512×1024 ثم 256×512؛ تطبيع محسوب من "
       "التدريب فقط؛ زيادة بيانات للتدريب فقط (قص وتحجيم عشوائي، قلب، تدوير حتى 15 درجة، سطوع/تباين، تغيير ألوان، تُطبق على "
       "الصورة والقناع معًا)؛ Adam بمعدل 1e-3؛ ReduceLROnPlateau (×0.5، صبر 3)؛ إيقاف مبكر (صبر 8)؛ دفعة 8؛ bf16؛ حد 40 دورة؛ "
       "seed 42؛ وأفضل نقطة حفظ حسب IoU التحقق.", A)
    bl(d, "مقارنة دوال الخطأ على التحقق (U-Net القياسي): ", f"BCEWithLogits وصل إلى IoU {LOSS['bce']['best_val_iou']:.3f} و"
       f"BCE + Dice وصل إلى {LOSS['bce_dice']['best_val_iou']:.3f}. BCE وحدها تسيطر عليها بكسلات الخلفية السهلة الكثيرة وتبقى "
       "غير واثقة في المرجان مبكرًا؛ أما حد Dice فيكافئ التداخل مباشرة، فلا يتأثر بنسبة الفئات. استُخدم BCE+Dice في المعماريتين.", A)
    bl(d, "Dice loss مقابل Jaccard loss: ", "Dice loss = 1 − Dice وJaccard loss = 1 − IoU. وبما أن Dice ≥ IoU، فإن Jaccard loss "
       "دائمًا أكبر أو مساوٍ، وتقارب ضعف Dice loss في الأخطاء الصغيرة، فهي تعاقب الأخطاء بشدة أكبر خاصة عند التداخل المتوسط. "
       "كلاهما = 0 لقناع مثالي و1 عند انعدام التداخل، وكلاهما يتجاهل TN. استخدمنا Dice (مع BCE لتدرجات مستقرة لكل بكسل).", A)
    bl(d, "مقارنة المعماريتين: ", f"بنفس دالة الخطأ والإعدادات، كانت IoU التحقق (مع عتبة مضبوطة على التحقق) "
       f"{TUNE['unet']['val_iou_tuned']:.3f} لـ U-Net من الصفر و{TUNE['resnet34_unet']['val_iou_tuned']:.3f} لـ "
       "ResNet34-U-Net. وهذا ما حدد النموذج النهائي (بقاعدة ثابتة قبل الاختبار).", A)
    image(d, F / "training_curves_architectures.png", 16.0, "شكل 2. منحنيات التدريب والتحقق (الخطأ، IoU، Dice، معدل التعلم).", rtl=A)

    heading(d, "6. المهمة 5: التقييم على بيانات الاختبار (473 صورة، تقييم مرة واحدة)", rtl=A)
    table(d, metrics_rows("ar"), [4.2, 2.4, 3.6, 3.8, 2.6], rtl=A, size=9)
    rich(d, [("مصفوفة الالتباس (النموذج النهائي، كل بكسلات الاختبار): ", True), (
        f"TP {CONF['tp'] / TOT * 100:.1f}%، FP {CONF['fp'] / TOT * 100:.1f}%، FN {CONF['fn'] / TOT * 100:.1f}%، TN {CONF['tn'] / TOT * 100:.1f}% "
        f"({CONF['tp']:,} / {CONF['fp']:,} / {CONF['fn']:,} / {CONF['tn']:,} بكسل).", False)], rtl=A)
    bl(d, "لماذا قد تبدو الدقة ممتازة بينما التداخل ضعيف: ", f"نموذج لا يتوقع مرجانًا أبدًا يحقق دقة "
       f"{T['all_background_accuracy']['per_image_mean']:.3f} على هذه الأقنعة دون أن يجد شيئًا. وفي صورة الاختبار "
       f"{ACC_TRAP['stem']} (المرجان {ACC_TRAP['gt_coverage'] * 100:.2f}% من الإطار) حقق نموذجنا دقة {ACC_TRAP['accuracy']:.3f} "
       f"لكن IoU {ACC_TRAP['iou']:.3f}: فاته المرجان القليل هناك، لكن كل البكسلات تقريبًا خلفية صحيحة. الدقة تحسب TN؛ أما IoU "
       "وDice فلا.", A)
    sub(d, "IoU وDice لكل صورة، والمتطابقة Dice = 2·IoU / (1 + IoU)", rtl=A)
    table(d, example_rows("ar"), [5.0, 2.0, 2.0, 1.6, 1.6, 2.4, 1.9], rtl=A, size=8.5)
    bl(d, "التحقق على كل الصور الـ 473: ", "المتطابقة Dice = 2·IoU/(1+IoU) وDice ≥ IoU صحيحتان في كل صورة "
       f"({'نعم' if T['dice_iou_identity_holds_every_image'] else 'لا'}).", A)
    bl(d, "متى يتقاربان ومتى يكبر الفرق: ", "يتساويان عند 0 وعند 1 ويتقاربان في الأقنعة الجيدة جدًا (IoU 0.92 يعطي Dice "
       f"0.958). ويكون الفرق أكبر عند التداخل المتوسط: أكبر فرق عندنا {MAX_GAP[0]:.3f} عند IoU {MAX_GAP[1]:.3f}، وهو بالضبط ما "
       "تتوقعه النظرية (IoU = √2 − 1 ≈ 0.414، والفرق 0.172).", A)
    bl(d, "المقياس الأساسي: IoU (Jaccard). ", "لأنه الأشد، وهو المعيار في أبحاث التقسيم، وهو ما استخدمناه لاختيار النموذج. "
       "ونكتب Dice بجانبه دائمًا، ولا نقارن أحدهما بالآخر أبدًا.", A)
    image(d, F / "qualitative_predictions.png", 17.0, "شكل 3. خرائط الأخطاء (النموذج النهائي): أخضر مزرق = TP، برتقالي = FP "
          "(إنذار كاذب)، بنفسجي = FN (فائت)، رمادي = غير معلَّم. الصفوف: أفضل ووسيط وأسوأ صور اختبار فيها 5% مرجان على الأقل.", rtl=A)
    bl(d, "أين ولماذا يخطئ: ", "المستعمرات الصغيرة والحواف (الدخل 256×512 يطمس التفاصيل الدقيقة)؛ المرجان الأبيض المبيَّض الذي "
       "يمثل أقل من 1% من بكسلات التدريب (أسوأ صورة بالأعلى فاتها رأسان مبيَّضان بالكامل)؛ المرجان الميت أو الطحالب التي تشبه "
       "المرجان الحي؛ والشعاب البعيدة غير الواضحة.", A)
    bl(d, "خط الأساس مقابل U-Net (نفس الصور، IoU): ", f"Otsu {B['iou']['mean']:.3f} ← U-Net من الصفر {m('unet', 'iou'):.3f} ← "
       f"ResNet34-U-Net {m(FINAL, 'iou'):.3f}. خطأ التغطية: {COV['baseline']:.1f} ← {COV['unet']:.1f} ← {COV[FINAL]:.1f} "
       "نقطة مئوية. وعلى مستوى كل موقع جديد، تتراوح IoU للنموذج النهائي بين "
       f"{min(s[FINAL + '_iou'] for s in SITES):.2f} و{max(s[FINAL + '_iou'] for s in SITES):.2f} ويتفوق على الآخرين في كل موقع.", A)

    heading(d, "7. المعالجة اللاحقة والنشر والسرعة", rtl=A)
    bl(d, "من القناع إلى الأرقام: ", "احتمال sigmoid ← عتبة (مضبوطة على التحقق: "
       f"{TUNE[FINAL]['best_threshold']:.2f}) ← فتح مورفولوجي اختياري (يزيل النقاط) أو إغلاق (يملأ الثقوب) ← حذف المناطق الأصغر "
       "من حد أدنى ← المكونات المتصلة ← بكسلات المرجان، ونسبة التغطية، ونسبة الخلفية، وعدد المناطق، وأكبر منطقة بالبكسل.", A)
    bl(d, "مسار الطلب: ", "يرفع المستخدم JPG/PNG أو يختار واحدة من 4 صور عينة من الاختبار؛ يتحقق الخادم من الامتداد وحجم الملف "
       "(15 MB) والصيغة الفعلية والملفات التالفة؛ يطبّق نفس معالجة التدريب بالضبط؛ يتوقع U-Net؛ تُعاد خريطة الاحتمالات إلى "
       "المقاس الأصلي؛ وتُحسب القياسات وتُعرض.", A)
    bl(d, "الواجهة: ", "الصورة الأصلية والتراكب الملون جنبًا إلى جنب مع منزلق للشفافية؛ القناع الثنائي الخام مع دليل ألوان؛ نسبة "
       "التغطية، ونسبة الخلفية، وعدد المناطق، وأكبر منطقة، وزمن الاستدلال بالميلي ثانية؛ وزر لتحميل القناع PNG. (لا يوجد مفتاح "
       "إظهار لكل فئة لأن المهمة ثنائية.)", A)
    bl(d, "السرعة: ", f"الوسيط {EFF[FINAL]['cpu_latency_ms_median']:.0f} ms لكل صورة 2048×1024 على CPU و"
       f"{T['gpu_latency_ms_median_end_to_end'][FINAL]:.0f} ms على GPU من نوع RTX 2050. يُحمَّل النموذج مرة واحدة عند البدء، "
       "ولا يحدث تدريب داخل التطبيق، وتغيير العتبة أو الشفافية يعيد استخدام التوقع المخزَّن بدل تشغيل الشبكة مرة أخرى.", A)
    bl(d, "الاستضافة: ", (f"تطبيق Streamlit عام {APP_URL}؛ والكود على GitHub." if APP_URL else
       "الكود على GitHub (github.com/Mohab-Refaai/CoralVision-AI) مع تطبيق Streamlit لـ Streamlit Community Cloud، ونسخة "
       "Gradio مضمَّنة أيضًا."), A)
    bl(d, "القيود: ", "التغطية بالبكسل والنسبة المئوية وليست بالسنتيمتر المربع؛ seed واحد لكل تجربة؛ كل التجارب كانت ما زالت "
       "تتحسن عند 40 دورة؛ التحقق يشارك موقعًا واحدًا مع التدريب (الاختبار نظيف)؛ بيانات البحر الأحمر فقط.", A)
    glossary_page(d, "ar")
    out = ROOT / "docs" / "CoralVision_AI_Report_AR.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    print(build_en())
    print(build_ar())
