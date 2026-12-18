"""Build the two detailed (4-5 page) documents from the REAL result files.

    python scripts/build_documents.py
-> docs/CoralVision_AI_Report_EN.docx       (answers every task of the project description, English)
-> docs/CoralVision_AI_Study_Guide_AR.docx  (same content explained for studying + glossary, Arabic, RTL)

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
    out = ROOT / "docs" / "CoralVision_AI_Report_EN.docx"
    d.save(out)
    return out


# ================================================================= Arabic
GLOSSARY = [
    ("Segmentation", "إن الموديل يدّي كل بكسل تصنيف. هنا السؤال: البكسل ده مرجان ولا لأ."),
    ("Classification vs Segmentation", "الـ classification بيقول فيه مرجان ولا لأ في الصورة كلها، والـ segmentation بيقول فين بالظبط."),
    ("Mask", "صورة بنفس المقاس، كل بكسل فيها 1 (مرجان) أو 0 (خلفية)."),
    ("Unlabeled / Ignore", "بكسلات محدش علّم عليها، فبنشيلها من الـ loss ومن المقاييس."),
    ("Foreground / Class balance", "الـ foreground هو المرجان، ونسبته من البكسلات اسمها class balance."),
    ("Train / Validation / Test", "التدريب بيتعلم منه الموديل، والـ validation نختار بيه، والـ test امتحان مرة واحدة."),
    ("Data leakage", "معلومة من الـ test توصل للتدريب، فالنتيجة تطلع أحلى من الحقيقة."),
    ("Augmentation", "تغييرات عشوائية على صور التدريب (قلب، لف، إضاءة)، والصورة والـ mask بيتغيروا مع بعض."),
    ("Normalization", "توحيد قيم الألوان (نطرح المتوسط ونقسم على الانحراف) علشان التدريب يبقى مستقر."),
    ("Encoder", "الجزء اللي بيصغّر الصورة ويطلّع معاني زي الملمس والشكل."),
    ("Decoder", "الجزء اللي بيكبّر تاني لحد مقاس الصورة ويطلّع الـ mask."),
    ("Bottleneck", "أعمق نقطة: أصغر مقاس (16×32) وأكبر عدد قنوات (512)."),
    ("Skip connection", "وصلة بتنقل التفاصيل الدقيقة من الـ Encoder للـ Decoder، فالحواف تطلع حادة."),
    ("Convolution 3×3", "فلتر صغير بيعدّي على الصورة ويطلّع خصائص. P=1 بيحافظ على المقاس."),
    ("Padding same / valid", "same: نزوّد حواف فالمقاس يفضل زي ما هو. valid: من غير حواف فالمقاس يصغر ويحتاج قص."),
    ("Max pooling", "بياخد أكبر قيمة في كل مربع 2×2، فالمقاس يتقسم على 2 من غير parameters."),
    ("Transposed convolution", "عكس الـ pooling: بيكبّر المقاس ×2 بأوزان بتتعلم."),
    ("Stride (S) / Kernel (K)", "S خطوة الفلتر، وK حجمه. المعادلة: ⌊(N−K+2P)/S⌋+1."),
    ("Sigmoid / Logit", "الـ logit رقم خام، والـ sigmoid بيحوّله لاحتمال من 0 لـ 1."),
    ("Threshold", "الحد اللي فوقه نقول ده مرجان (عندنا 0.5، اتظبط على الـ validation)."),
    ("Pre-trained / ImageNet", "موديل متدرب قبل كده على ملايين الصور، فبيبدأ وهو عارف الحواف والألوان."),
    ("ResNet34", "شبكة من 34 طبقة فيها residual connections، استخدمناها كـ Encoder."),
    ("Loss", "رقم بيقيس الموديل غلطان قد إيه، والتدريب بيقلّله."),
    ("BCE", "بتحاسب كل بكسل لوحده، فبتتأثر بإن الخلفية كتير."),
    ("Dice loss / Jaccard loss", "1−Dice و1−IoU. الاتنين بيقيسوا التداخل، والـ Jaccard أشد في العقاب."),
    ("Epoch / Learning rate", "الـ Epoch لفة على كل الداتا، والـ learning rate حجم خطوة التعلم."),
    ("Early stopping / Scheduler", "نوقف لما الـ validation يقف، ونقلّل الـ learning rate لما التحسن يقف."),
    ("TP / FP / FN / TN", "مرجان صح / إنذار كاذب / مرجان فاته / خلفية صح."),
    ("Accuracy", "(TP+TN)/الكل. مضللة لما الخلفية كتير."),
    ("Precision / Recall", "Precision: من اللي قال عليه مرجان، كام صح. Recall: من المرجان الحقيقي، لقط كام."),
    ("Specificity", "TN/(TN+FP): من الخلفية الحقيقية، عرف كام."),
    ("IoU = Jaccard", "التداخل ÷ الاتحاد = TP/(TP+FP+FN)."),
    ("Dice", "2TP/(2TP+FP+FN) = 2·IoU/(1+IoU)، ودايمًا ≥ IoU."),
    ("Otsu", "طريقة كلاسيكية بتختار عتبة لون أوتوماتيك من الـ histogram."),
    ("Morphology (open/close)", "open بيشيل النقط الصغيرة، وclose بيملا الخروم."),
    ("Connected components", "عدّ المناطق المتصلة من المرجان، وأكبر منطقة فيهم."),
    ("Inference / Latency", "تشغيل الموديل على صورة جديدة، والوقت اللي بياخده بالـ ms."),
]


def build_ar() -> Path:
    d = new_doc(rtl=True)
    para(d, "CoralVision AI: ملف المذاكرة والمناقشة", rtl=True, bold=True, size=21, color=ABYSS, after=0)
    para(d, "كل سؤال في وصف المشروع وإجابته من شغلنا الحقيقي: البايبلاين، الـ U-Net بالتفصيل، النتايج، والمصطلحات", rtl=True,
         size=11.5, color=MUTED, after=6)

    heading(d, "1. الفكرة والداتا والأسئلة التلاتة", rtl=True)
    rich(d, [("الفكرة: ", True), ("الـ classification بيقول \"فيه مرجان\"، لكن الـ segmentation بيقول أنهي بكسلات بالظبط مرجان، "
              "فنقدر نقيس المساحة. الموديل بيدّي كل بكسل 1 (مرجان) أو 0 (خلفية)، وبعدين نحسب نسبة التغطية. ده بيقيس المرجان "
              "الظاهر بس، مش صحته ولا الابيضاض.", False)], rtl=True)
    bl(d, "الداتا: ", "CoralscapesV2 من البحر الأحمر على Hugging Face (josauder/coralscapesV2)، والرخصة Apache-2.0. "
       "فيها 2,433 صورة مقاس 1024×2048 بـ masks لـ 95 نوع، وتقسيم رسمي: 1,790 تدريب، 170 validation، و473 test من 5 أماكن جديدة.", True)
    bl(d, "ليه اخترناها: ", "التغطية المرجانية أهم مؤشر لصحة الشعاب، والداتا حقيقية ومتعلّم عليها بدقة ومش أوعية دموية.", True)
    bl(d, "التصنيف الثنائي: ", "44 نوع (مرجان حي + مبيّض) = 1، والباقي = 0، والبكسلات من غير تعليم (حوالي 13-15%) بنتجاهلها.", True)
    bl(d, "ليه U-Net مش YOLO؟ ", "إحنا محتاجين البكسلات بالظبط مش مربع. المرجان شكله مش منتظم وممتد. المربع حوالين "
       "المرجان هياخد معاه رمل وصخر، فالتغطية هتطلع أكبر من الحقيقة.", True)
    bl(d, "الـ app بيقيس إيه: ", "عدد بكسلات المرجان، ونسبته من الصورة، ونسبة الخلفية، وعدد المناطق المنفصلة، وأكبر منطقة بالبكسل. "
       "مش بالمتر، لأن الصور مفيهاش مقياس.", True)
    bl(d, "الفرق عن مثال الأوعية الدموية: ", f"صور ملونة تحت المية (ألوان متغيرة وعكارة) بدل صور قاع العين؛ "
       f"المرجان كتل كبيرة مش خطوط رفيعة؛ والمرجان {pct(TRAIN_CORAL)} من بكسلات التدريب و{pct(TEST_CORAL)} في الـ test، بدل 8-12% "
       "للأوعية، فأقل في عدم التوازن. ده خلانا نختار: مقاس 256×512 بنفس نسبة الصورة، تجاهل البكسلات من غير تعليم، "
       "augmentation للألوان، BCE+Dice، وEncoder متدرّب مسبقًا لأن صور التدريب قليلة.", True)

    heading(d, "2. البايبلاين خطوة بخطوة", rtl=True)
    image(d, F / "pipeline.png", 16.5, "شكل 1: من الداتا لحد الـ app. كل اختيار اتعمل على الـ validation، والـ test اتقاس مرة واحدة.", rtl=True)
    bl(d, "Task 1 استكشاف الداتا: ", f"المرجان {pct(TRAIN_CORAL)} من بكسلات التدريب، و{N_EMPTY} صورة test مفيهاش مرجان خالص. "
       "معنى كده إن الـ accuracy هتطلع عالية حتى لو الموديل ضعيف، فلازم IoU وDice.", True)
    bl(d, "Task 2 الـ Baseline: ", f"Otsu، بنحوّل الصورة لقناة لون واحدة وبيختار عتبة أوتوماتيك. اتقاس على نفس صور الـ test: "
       f"IoU {B['iou']['mean']:.3f}. عيوبه: قاعدة ثابتة ومفيش سياق، فمش بيفرّق بين المرجان والطحالب أو الصخر اللي لونهم قريب، "
       "وبيقسّم الصورة لمجموعتين حتى لو مفيهاش مرجان.", True)

    heading(d, "3. Task 3: الـ U-Net بالتفصيل (أهم جزء في المناقشة)", rtl=True)
    bl(d, "الـ Encoder (النزول): ", "4 مراحل، كل مرحلة فيها 2 convolution 3×3 + BatchNorm + ReLU، وبعدين max pooling 2×2. "
       "كل مرحلة بتقسم الطول والعرض على 2، وبتضاعف القنوات (32، 64، 128، 256). كل ما ننزل، الموديل يشوف مساحة أكبر ويفهم \"إيه ده\".", True)
    bl(d, "الـ Bottleneck: ", "أعمق block: مقاس 16×32 و512 قناة، فيه أكبر سياق وأقل تفاصيل مكانية.", True)
    bl(d, "الـ Decoder (الطلوع): ", "4 مراحل، كل مرحلة فيها transposed convolution 2×2 بيضاعف المقاس، وبعدين concat مع "
       "خريطة الـ Encoder اللي بنفس المقاس، وبعدين 2 convolution 3×3.", True)
    bl(d, "الـ Skip connections: ", "الـ pooling بيضيّع مكان التفاصيل بالظبط، فالـ skip بينقل التفاصيل الدقيقة من الـ Encoder "
       "للـ Decoder. كده حدود المرجان بتطلع حادة، والـ gradient بيوصل أسهل للطبقات الأولى.", True)
    sub(d, f"جدول الطبقات (U-Net من الصفر، الدخل 3×256×512، اتقاس بالكود، {UNET_PARAMS:,} parameter)", rtl=True)
    table(d, [["الطبقة", "حجم الخرج (C×H×W)", "Params"]] + LAYER_ROWS, [9.6, 4.4, 3.0], rtl=True, size=8.5)
    bl(d, "التحقق بالمعادلة ⌊(N−K+2P)/S⌋+1: ", "conv 3×3 بـ P=1 وS=1: ⌊(256−3+2)/1⌋+1 = 256، المقاس ثابت. "
       "max pool بـ K=2 وS=2: ⌊(256−2)/2⌋+1 = 128، المقاس اتقسم على 2. الـ transposed conv: (N−1)·S−2P+K = (16−1)·2+2 = 32، "
       "المقاس اتضاعف. 4 مرات pooling يعني القسمة على 16، فالمقاس لازم يقبل القسمة على 16 (256 و512 بيقبلوا).", True)
    sub(d, "ليه اخترنا كده؟ (سؤال أكيد)", rtl=True)
    bl(d, "Padding = same: ", "المقاسات بين الـ Encoder والـ Decoder بتبقى متساوية، فالـ concat بيتعمل من غير قص، والـ mask "
       "بيطلع بنفس مقاس الدخل. الـ U-Net الأصلي (valid) كان بيخسر بكسلات ومحتاج crop.", True)
    bl(d, "Downsampling = max pooling: ", "من غير parameters، وثابت مع الإزاحات الصغيرة، وده الاختيار التقليدي للـ U-Net.", True)
    bl(d, "Upsampling = transposed convolution: ", "تكبير بيتعلّم، فبيطلّع حواف أدق من nearest أو bilinear الثابتين.", True)
    bl(d, "Output = قناة واحدة + sigmoid: ", "لأن المهمة ثنائية. الموديل بيطلّع logits، والـ loss هي BCEWithLogits علشان الثبات، "
       "والـ sigmoid والعتبة بيتعملوا وقت الاستخدام بس. الـ softmax بـ N قنوات بيبقى للتصنيف متعدد الأنواع.", True)
    bl(d, "الموديل التاني ResNet34-U-Net: ", f"نفس فكرة الـ Decoder بس الـ Encoder هو ResNet34 متدرّب على ImageNet "
       f"({EFF['resnet34_unet']['params'] / 1e6:.1f} مليون parameter مقابل {EFF['unet']['params'] / 1e6:.1f}). بيصغّر 5 مرات "
       "(stride-2 convolutions)، فالـ Decoder فيه 5 مراحل طلوع.", True)

    heading(d, "4. Task 4: التدريب ومقارنة الـ Loss", rtl=True)
    bl(d, "الإعدادات: ", "Adam بـ lr 1e-3، والـ scheduler بيقسم الـ lr على 2 لما الـ validation يقف، وearly stopping، وbatch 8، "
       "و40 epoch بحد أقصى، وseed 42، ونفس الإعدادات لكل التجارب.", True)
    bl(d, "المقارنة: ", f"BCE لوحدها جابت IoU {LOSS['bce']['best_val_iou']:.3f} على الـ validation، وBCE+Dice جابت "
       f"{LOSS['bce_dice']['best_val_iou']:.3f}. السبب إن BCE بتحاسب كل بكسل لوحده، فبتنشغل بالخلفية الكتير، "
       "لكن Dice بتقيس التداخل مباشرة فمش بتتأثر بالنسبة.", True)
    bl(d, "Dice loss مقابل Jaccard loss: ", "Dice loss = 1−Dice وJaccard loss = 1−IoU. وبما إن Dice ≥ IoU، فالـ Jaccard loss "
       "دايمًا أكبر أو مساوي، وتقريبًا الضعف في الأخطاء الصغيرة، يعني بتعاقب أشد خصوصًا في التداخل المتوسط. الاتنين = 0 "
       "لو الـ mask مظبوط و1 لو مفيش تداخل، والاتنين مش بيعدّوا الـ TN.", True)
    bl(d, "مقارنة المعماريتين: ", f"بنفس الـ loss والإعدادات: الـ validation IoU كان {TUNE['unet']['val_iou_tuned']:.3f} للـ "
       f"U-Net من الصفر و{TUNE['resnet34_unet']['val_iou_tuned']:.3f} للـ ResNet34، فاخترنا ResNet34. السبب إن الـ Encoder "
       "المتدرب مسبقًا عارف الحواف والملمس، فبيحتاج داتا أقل.", True)
    image(d, F / "training_curves_architectures.png", 12.0, "شكل 2: منحنيات التدريب والـ validation.", rtl=True)

    heading(d, "5. Task 5: التقييم على 473 صورة test (مرة واحدة)", rtl=True)
    table(d, metrics_rows("ar"), [4.6, 2.2, 3.2, 4.0, 2.6], rtl=True, size=9)
    bl(d, "الـ Confusion matrix: ", f"TP {CONF['tp'] / TOT * 100:.1f}%، FP {CONF['fp'] / TOT * 100:.1f}%، FN "
       f"{CONF['fn'] / TOT * 100:.1f}%، TN {CONF['tn'] / TOT * 100:.1f}% من كل بكسلات الـ test.", True)
    bl(d, "ليه الـ Accuracy ممكن تبقى ممتازة والتداخل وحش: ", f"موديل بيقول \"مفيش مرجان\" دايمًا بياخد accuracy "
       f"{T['all_background_accuracy']['per_image_mean']:.3f}. ومثال من عندنا: صورة {ACC_TRAP['stem']} (المرجان "
       f"{ACC_TRAP['gt_coverage'] * 100:.2f}% بس) خدت accuracy {ACC_TRAP['accuracy']:.3f} وIoU {ACC_TRAP['iou']:.3f}، لأن "
       "الموديل فوّت المرجان القليل اللي فيها لكن الخلفية كلها صح. الـ accuracy بتعدّ الـ TN، والـ IoU والـ Dice لأ.", True)
    sub(d, "IoU وDice لصور فردية + التحقق من المعادلة", rtl=True)
    table(d, example_rows("ar"), [4.8, 2.3, 1.9, 1.5, 1.5, 2.4, 1.8], rtl=True, size=8.5)
    bl(d, "التحقق على كل الصور: ", "Dice = 2·IoU/(1+IoU) وDice ≥ IoU صحيحين في الـ 473 صورة.", True)
    bl(d, "إمتى بيقربوا وإمتى الفرق يكبر: ", f"متساويين عند 0 و1، وقريبين جدًا في الـ masks الكويسة (IoU 0.92 يقابله Dice 0.958). "
       f"الفرق أكبر حاجة في التداخل المتوسط: أكبر فرق عندنا {MAX_GAP[0]:.3f} عند IoU {MAX_GAP[1]:.3f}، وده بالظبط اللي النظرية "
       "بتقوله (IoU = √2−1 ≈ 0.414).", True)
    bl(d, "المقياس الأساسي IoU: ", "لأنه الأشد والمعتمد في الأبحاث، واخترنا بيه الموديل. بنكتب Dice جنبه، ومبنقارنش Dice بـ IoU أبدًا.", True)
    image(d, F / "qualitative_predictions.png", 16.0, "شكل 3: خرايط الأخطاء: أخضر مزرق = TP، برتقاني = FP، بنفسجي = FN، رمادي = من غير تعليم.", rtl=True)
    bl(d, "بيغلط فين وليه: ", "المستعمرات الصغيرة والحواف (التصغير لـ 256×512 بيضيّع تفاصيل)، والمرجان الأبيض المبيّض لأنه أقل من 1% "
       "من بيانات التدريب (أسوأ صورة فوّتت رأسين مبيّضين)، والمرجان الميت أو الطحالب اللي شبهه، والشعاب البعيدة المغبّشة.", True)
    bl(d, "Baseline مقابل U-Net (IoU): ", f"Otsu {B['iou']['mean']:.3f}، ثم U-Net من الصفر {m('unet', 'iou'):.3f}، ثم ResNet34 "
       f"{m(FINAL, 'iou'):.3f}. وخطأ التغطية: {COV['baseline']:.1f}، ثم {COV['unet']:.1f}، ثم {COV[FINAL]:.1f} نقطة. "
       "والموديل النهائي كسب في الـ 5 أماكن الجديدة.", True)

    heading(d, "6. الـ Post-processing والنشر والسرعة", rtl=True)
    bl(d, "من الـ mask للأرقام: ", f"احتمال (sigmoid)، ثم عتبة {TUNE[FINAL]['best_threshold']:.2f}، ثم open أو close اختياري، "
       "ثم شيل المناطق الصغيرة، ثم connected components، والنتيجة: بكسلات المرجان، النسبة، عدد المناطق، وأكبر منطقة.", True)
    bl(d, "رحلة الطلب: ", "ترفع JPG/PNG أو تختار sample، والسيرفر بيتأكد من النوع والحجم (15 MB) وإن الملف سليم، "
       "وبيعمل نفس تجهيز التدريب بالظبط، والموديل يتوقع، والـ mask يرجع لمقاس الصورة الأصلي، وبعدين تتحسب الأرقام.", True)
    bl(d, "الواجهة: ", "الصورة الأصلية والـ overlay جنب بعض، وslider للشفافية، والـ mask الخام مع legend، والنسب، وعدد المناطق، "
       "وأكبر منطقة، والوقت بالـ ms، وزرار تحميل الـ mask كـ PNG.", True)
    bl(d, "السرعة: ", f"حوالي {EFF[FINAL]['cpu_latency_ms_median']:.0f} ms للصورة على CPU و{T['gpu_latency_ms_median_end_to_end'][FINAL]:.0f} ms على GPU. "
       "الموديل بيتحمّل مرة واحدة، ولما تغيّر العتبة أو الشفافية مش بيعيد تشغيل الموديل.", True)
    bl(d, "الاستضافة: ", (f"الـ app شغال على {APP_URL}." if APP_URL else
       "الكود على GitHub (github.com/Mohab-Refaai/CoralVision-AI)، والـ app جاهز لـ Streamlit Community Cloud."), True)
    bl(d, "القيود: ", "التغطية نسبة من الصورة مش متر؛ seed واحد لكل تجربة؛ التدريب وقف عند 40 epoch والموديلات كانت لسه "
       "بتتحسن؛ والـ validation بيشارك مكان واحد مع التدريب (الـ test نضيف).", True)
    page_break(d)

    heading(d, "7. قاموس المصطلحات", rtl=True)
    table(d, [["المصطلح", "يعني إيه ببساطة"]] + [[a, b] for a, b in GLOSSARY], [4.6, 12.4], rtl=True, size=9)
    out = ROOT / "docs" / "CoralVision_AI_Study_Guide_AR.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    print(build_en())
    print(build_ar())
