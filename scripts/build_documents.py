"""Build the two 3-page study/report documents from the REAL result files.

    python scripts/build_documents.py
-> docs/CoralVision_AI_Report_EN.docx   (pipeline + results, English)
-> docs/CoralVision_AI_Study_Guide_AR.docx (pipeline, results, glossary, Arabic, RTL)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "reports", ROOT / "reports" / "figures"
ABYSS, MUTED = RGBColor(0x0B, 0x39, 0x54), RGBColor(0x4A, 0x66, 0x72)

T = json.loads((R / "test_results.json").read_text())
FINAL = T["final_model"]
TP, B = T["test_per_image"], T["baseline"]["per_image"]
EFF, TUNE, LOSS = T["efficiency"], T["validation_tuning"], T["loss_comparison_validation"]
COV = T["coverage_mae_pct_points"]
CONF = T["test_pooled_confusion"][FINAL]
_DEP = R / "deployment.json"
_dep = json.loads(_DEP.read_text()) if _DEP.exists() else {}
# The public link is only written into the documents once the Space was verified RUNNING.
SPACE_URL = _dep["url"] if _dep.get("verified") else None
APP_WHERE_EN = f"in a public web app: {SPACE_URL}" if SPACE_URL else "in a Gradio web app prepared for Hugging Face Spaces"


# ---------------------------------------------------------------- helpers
def new_doc(rtl: bool = False) -> Document:
    d = Document()
    sec = d.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri" if not rtl else "Arial", Pt(11)
    st.element.rPr.rFonts.set(qn("w:cs"), "Arial")
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.1
    return d


def set_rtl(p) -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.append(OxmlElement("w:bidi"))   # paragraph direction RTL; alignment follows (start = right)


def run(p, text: str, bold=False, size=None, color=None, rtl=False, italic=False):
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
        szcs = OxmlElement("w:szCs"); szcs.set(qn("w:val"), str(int(size * 2)))
        r._r.get_or_add_rPr().append(szcs)
    if bold:
        r._r.get_or_add_rPr().append(OxmlElement("w:bCs"))
    if color:
        r.font.color.rgb = color
    if rtl:
        r._r.get_or_add_rPr().append(OxmlElement("w:rtl"))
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


def rich(d, parts: list[tuple[str, bool]], rtl=False, bullet=False, after=3):
    """Paragraph from (text, bold) parts; optional bullet."""
    # LTR documents use Word's bullet list; RTL lists use a leading marker so it sits on the right.
    p = d.add_paragraph(style="List Bullet" if bullet and not rtl else None)
    if rtl:
        set_rtl(p)
    p.paragraph_format.space_after = Pt(after)
    if bullet and rtl:
        run(p, "•  ", rtl=True, color=ABYSS)
    for text, bold in parts:
        run(p, text, bold=bold, rtl=rtl)
    return p


def heading(d, text, rtl=False, size=14):
    p = para(d, text, rtl=rtl, bold=True, size=size, color=ABYSS, after=3)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.keep_with_next = True
    return p


def table(d, rows, widths_cm, rtl=False, header=True, size=9.5):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if rtl:
        tblPr = t._tbl.tblPr
        tblPr.append(OxmlElement("w:bidiVisual"))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths_cm[j])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if rtl:
                set_rtl(p)
            run(p, str(val), bold=(header and i == 0), size=size, rtl=rtl,
                color=RGBColor(0xFF, 0xFF, 0xFF) if header and i == 0 else None)
            if header and i == 0:
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "0B3954")
                c._tc.get_or_add_tcPr().append(sh)
            elif i % 2 == 0:
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "E9F3F6")
                c._tc.get_or_add_tcPr().append(sh)
    return t


def image(d, path, width_cm, caption=None, rtl=False):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if caption:
        c = para(d, caption, rtl=rtl, size=8.5, color=MUTED, after=4, italic=not rtl, align=WD_ALIGN_PARAGRAPH.CENTER)
        if rtl:
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def page_break(d):
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def m(a, k):
    return TP[a][k]["mean"]


NAME = {"unet": "Standard U-Net (scratch)", "resnet34_unet": "ResNet34-U-Net (ImageNet)"}


# ---------------------------------------------------------------- English
def build_en() -> Path:
    d = new_doc()
    para(d, "CoralVision AI", bold=True, size=24, color=ABYSS, after=0)
    para(d, "Underwater coral reef segmentation and coverage analysis using U-Net: pipeline and results",
         size=12.5, color=MUTED, after=6)
    rich(d, [("Summary. ", True), (
        "We built a reproducible pipeline that marks every pixel of visible coral in an underwater photo and reports "
        "coral coverage (coral pixels / all pixels x 100). On 473 test images from 5 dive sites never used in training, the "
        f"final model (U-Net with a pre-trained ResNet34 encoder) reaches IoU {m(FINAL, 'iou'):.3f} and Dice {m(FINAL, 'dice'):.3f}, "
        f"against {B['iou']['mean']:.3f} / {B['dice']['mean']:.3f} for a classical Otsu baseline. Its coverage estimate is off by "
        f"{COV[FINAL]:.1f} percentage points on average. The model runs {APP_WHERE_EN}.", False)])

    heading(d, "1. Problem and data")
    rich(d, [("Goal. ", True), ("Binary semantic segmentation: coral = 1, everything else = 0. The output is visible coral "
              "coverage, not coral health, bleaching diagnosis or species.", False)], bullet=True)
    rich(d, [("Dataset. ", True), ("CoralscapesV2 (Sauder et al., ECCV 2026 Workshop on Marine Vision; Apache-2.0): 2,433 "
              "Red Sea images at 1024x2048 with pixel masks over 95 classes. Official splits: train 1,790 (34 sites), "
              "validation 170 (3 sites), test 473 (5 sites). A validation script checked every file and returned PASS.", False)], bullet=True)
    rich(d, [("Labels. ", True), ("44 classes (alive and bleached coral) = 1, the other 51 = 0. Unlabeled pixels (id 0, about "
              "13-15%) are ignored in training and evaluation. Coral is about 25% of labelled train pixels and 14% in "
              "validation and test, so the classes are imbalanced.", False)], bullet=True)
    rich(d, [("Data issues found. ", True), ("Train and validation share one site (site30), so validation scores are "
              "optimistic. Test is site-disjoint. One test frame appears twice with two annotations (99.8% binary agreement).", False)], bullet=True)

    heading(d, "2. Pipeline")
    image(d, F / "pipeline.png", 17.0, "Figure 1. End-to-end pipeline. Every choice is made on validation; the test set is used once.")
    rich(d, [("Preprocessing. ", True), ("Images are downscaled once to 512x1024 (area interpolation), then resized to the "
              "256x512 network input (bilinear) and normalised. Masks always use nearest-neighbour, so no class ids are "
              "invented. The app uses exactly the same code path and resizes the mask back to the original size.", False)], bullet=True)
    rich(d, [("Augmentation (train only). ", True), ("Random crop and scale, horizontal and vertical flips, rotation of "
              "up to 15 degrees, brightness and contrast, colour jitter. Image and mask are transformed together; a unit test "
              "checks their alignment.", False)], bullet=True)
    page_break(d)

    heading(d, "3. Models and training")
    table(d, [["", NAME["unet"], NAME["resnet34_unet"]],
              ["Encoder", "4 x (2 conv3x3 + BN + ReLU) + max-pool", "ResNet34 pre-trained on ImageNet"],
              ["Decoder", "transposed conv x2, skip concat, double conv", "same blocks, 5 up-steps"],
              ["Parameters / weights", f"{EFF['unet']['params'] / 1e6:.1f} M / {EFF['unet']['weights_mb_fp32']:.0f} MB",
               f"{EFF['resnet34_unet']['params'] / 1e6:.1f} M / {EFF['resnet34_unet']['weights_mb_fp32']:.0f} MB"],
              ["Training time (RTX 2050)", f"{EFF['unet']['train_time_min']:.0f} min", f"{EFF['resnet34_unet']['train_time_min']:.0f} min"]],
          [4.2, 6.4, 6.4])
    para(d, after=2)
    rich(d, [("Same conditions for both: ", True), ("official splits, augmentation, Adam (lr 1e-3), ReduceLROnPlateau, "
              "early stopping, batch 8, bf16, a budget of 40 epochs, seed 42. The output is 1 logit per pixel; sigmoid is "
              "applied only at inference. Skip connections carry high-resolution detail to the decoder, and padding = 1 "
              "keeps sizes so features concatenate without cropping.", False)], bullet=True)
    rich(d, [("Loss comparison (standard U-Net, validation IoU): ", True),
             (f"BCEWithLogits {LOSS['bce']['best_val_iou']:.3f} vs BCEWithLogits + Dice {LOSS['bce_dice']['best_val_iou']:.3f}. "
              "The Dice term optimises overlap directly and copes better with the coral/background imbalance, so BCE+Dice "
              "was used for both architectures. Weighted BCE and focal loss were not run: the imbalance is moderate "
              "(1:3 to 1:6), and Dice plus threshold tuning address it.", False)], bullet=True)
    rich(d, [("Selection (validation only): ", True),
             (f"threshold tuned per model (U-Net {TUNE['unet']['best_threshold']:.2f}, ResNet34 {TUNE['resnet34_unet']['best_threshold']:.2f}); "
              f"tuned validation IoU {TUNE['unet']['val_iou_tuned']:.3f} vs {TUNE['resnet34_unet']['val_iou_tuned']:.3f}. "
              "The rule was fixed before testing: higher validation IoU wins; within 0.01, the faster model wins. "
              "ResNet34-U-Net won, and it is also faster on CPU.", False)], bullet=True)

    heading(d, "4. Test results (473 images, 5 unseen sites, evaluated once)")
    rows = [["Metric (per-image mean)", "Otsu baseline", NAME["unet"], NAME["resnet34_unet"] + " (final)"]]
    for k, lab in (("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"), ("recall", "Recall"),
                   ("specificity", "Specificity"), ("accuracy", "Accuracy")):
        rows.append([lab, f"{B[k]['mean']:.3f}", f"{m('unet', k):.3f}", f"{m('resnet34_unet', k):.3f}"])
    rows.append(["Coverage error (pp)", f"{COV['baseline']:.1f}", f"{COV['unet']:.1f}", f"{COV['resnet34_unet']:.1f}"])
    rows.append(["Median latency GPU / CPU", "-", f"{T['gpu_latency_ms_median_end_to_end']['unet']:.0f} / {EFF['unet']['cpu_latency_ms_median']:.0f} ms",
                 f"{T['gpu_latency_ms_median_end_to_end']['resnet34_unet']:.0f} / {EFF['resnet34_unet']['cpu_latency_ms_median']:.0f} ms"])
    table(d, rows, [4.6, 3.2, 4.4, 4.8])
    para(d, after=2)
    total = sum(CONF.values())
    rich(d, [("Confusion (final model, all test pixels): ", True),
             (f"TP {CONF['tp'] / total * 100:.1f}%, FP {CONF['fp'] / total * 100:.1f}%, FN {CONF['fn'] / total * 100:.1f}%, "
              f"TN {CONF['tn'] / total * 100:.1f}%. Dice = 2·IoU/(1+IoU) and Dice ≥ IoU hold for every test image.", False)], bullet=True)
    rich(d, [("Why accuracy misleads: ", True),
             (f"a model that never predicts coral already scores {T['all_background_accuracy']['per_image_mean']:.3f} "
              "accuracy on these labels while finding no coral, so we judge on IoU and Dice.", False)], bullet=True)
    page_break(d)

    image(d, F / "metrics_baseline_vs_unet.png", 15.5, "Figure 2. Test metrics on identical images: Otsu, standard U-Net and ResNet34-U-Net.")
    image(d, F / "qualitative_predictions.png", 17.0, "Figure 3. Best, median and worst test images (final model). Error maps: aqua TP, orange FP, violet FN.")
    heading(d, "5. Findings, limitations and the app")
    sites = T["per_site"]
    lo, hi = min(sites, key=lambda p: p[f"{FINAL}_iou"]), max(sites, key=lambda p: p[f"{FINAL}_iou"])
    rich(d, [("Pre-training mattered most: ", True), ("with the same data and budget, the ImageNet encoder raised test IoU from "
              f"{m('unet', 'iou'):.3f} to {m('resnet34_unet', 'iou'):.3f} and cut the coverage error from {COV['unet']:.1f} to {COV[FINAL]:.1f} points. "
              f"It wins at all 5 unseen sites (IoU {lo[FINAL + '_iou']:.2f} at {lo['site']} to {hi[FINAL + '_iou']:.2f} at {hi['site']}).", False)], bullet=True)
    rich(d, [("Typical errors: ", True), ("small colonies and boundaries. White bleached coral is under 1% of training "
              "pixels and is the most common complete miss.", False)], bullet=True)
    rich(d, [("Limitations: ", True), ("coverage is in pixels and % only, with no physical area (no calibration); "
              "256x512 input; one seed per run; all runs were still improving at 40 epochs; Red Sea data only.", False)], bullet=True)
    rich(d, [("App: ", True), ("JPG/PNG upload with validation, 4 samples, original image and overlay side by side, opacity "
              "slider, binary mask, legend, coverage %, background %, regions, largest region, inference time, and PNG "
              f"mask download. CPU inference takes about {EFF[FINAL]['cpu_latency_ms_median']:.0f} ms per image. {SPACE_URL or ''}", False)], bullet=True)
    out = ROOT / "docs" / "CoralVision_AI_Report_EN.docx"
    d.save(out)
    return out


# ---------------------------------------------------------------- Arabic
GLOSSARY = [
    ("Segmentation (تقسيم الصورة)", "إن الموديل يدّي كل بكسل في الصورة تصنيف. هنا: البكسل ده مرجان ولا لأ."),
    ("Pixel (بكسل)", "أصغر نقطة في الصورة. الصورة هنا 1024×2048 يعني حوالي 2 مليون بكسل."),
    ("Mask (قناع)", "صورة بنفس مقاس الأصلية، كل بكسل فيها رقم: 1 = مرجان، 0 = خلفية."),
    ("Binary (ثنائي)", "حاجتين بس: مرجان أو مش مرجان."),
    ("Unlabeled / Ignore", "بكسلات محدش علّم عليها في الداتا. بنشيلها من الحساب خالص، لأننا مش عارفين هي إيه."),
    ("Train / Validation / Test", "التدريب يتعلّم منه الموديل، والـ Validation نختار بيه الإعدادات، والـ Test امتحان نهائي بيتعمل مرة واحدة."),
    ("Data leakage (تسريب)", "إن معلومة من الـ test توصل للتدريب أو للاختيار، فالنتيجة تطلع أحلى من الحقيقة. منعناه."),
    ("Preprocessing", "تجهيز الصورة قبل الموديل: تصغير المقاس وتوحيد قيم الألوان (Normalization)."),
    ("Augmentation", "تغييرات عشوائية على صور التدريب (قلب، لف، إضاءة) علشان الموديل يتعلم من حالات أكتر."),
    ("U-Net", "شبكة شكلها حرف U: Encoder بيصغّر ويفهم، وDecoder بيكبّر ويرجّع الـ mask."),
    ("Encoder / Decoder", "الـ Encoder بيلخّص الصورة لمعاني (ملمس، شكل)، والـ Decoder بيرجّعها لخريطة بنفس المقاس."),
    ("Bottleneck", "أعمق نقطة في الشبكة: أصغر مقاس وأكبر فهم للسياق."),
    ("Skip connection", "وصلة بتنقل تفاصيل دقيقة من الـ Encoder للـ Decoder، فحدود المرجان تطلع حادة."),
    ("Pre-trained / ImageNet", "موديل اتدرب قبل كده على ملايين الصور العامة، فبيبدأ وهو عارف الحواف والألوان."),
    ("ResNet34", "شبكة معروفة من 34 طبقة استخدمناها كـ Encoder متدرّب مسبقًا."),
    ("Loss (دالة الخطأ)", "رقم بيقيس الموديل غلطان قد إيه أثناء التدريب، والتدريب بيحاول يقلّله."),
    ("BCE", "Binary Cross-Entropy: بتعاقب على كل بكسل غلط لوحده."),
    ("Dice loss", "بتقيس التداخل بين التوقع والحقيقة، فمش بتتأثر بإن المرجان أقل من الخلفية."),
    ("Epoch", "لفة كاملة على كل صور التدريب. دربنا 40 لفة."),
    ("Learning rate / Scheduler", "حجم خطوة التعلم، والـ scheduler بيقلّلها لما التحسن يقف."),
    ("Early stopping", "نوقف التدريب لو الـ validation ما اتحسنش فترة."),
    ("Threshold (عتبة)", "الموديل بيدّي احتمال من 0 لـ 1، والعتبة (0.5) هي اللي نقول فوقها: ده مرجان."),
    ("TP / FP / FN / TN", "TP مرجان اتلقط صح، FP قال مرجان وهو مش مرجان، FN مرجان فاته، TN خلفية صح."),
    ("Confusion matrix", "جدول بيجمع الأربع أرقام اللي فوق."),
    ("Accuracy", "نسبة البكسلات الصح كلها. مضللة هنا، لأن الخلفية كتير."),
    ("Precision", "من اللي قال عليه مرجان، كام في المية مرجان فعلًا."),
    ("Recall", "من المرجان الحقيقي، لقط كام في المية."),
    ("Specificity", "من الخلفية الحقيقية، عرف كام في المية إنها خلفية."),
    ("IoU", "التداخل ÷ الاتحاد بين التوقع والحقيقة. أهم مقياس عندنا."),
    ("Dice", "2×التداخل ÷ (التوقع + الحقيقة). دايمًا ≥ IoU."),
    ("Otsu (Baseline)", "طريقة كلاسيكية من غير تعلّم، بتختار عتبة لون أوتوماتيك. بنقارن بيها."),
    ("Coverage %", "نسبة بكسلات المرجان من الصورة × 100. مش مساحة حقيقية بالمتر."),
    ("Connected components", "عدّ المناطق المتصلة من المرجان في الـ mask، وأكبر منطقة فيهم."),
    ("Inference", "استخدام الموديل بعد التدريب على صورة جديدة (في الـ app)."),
]


def build_ar() -> Path:
    d = new_doc(rtl=True)
    para(d, "CoralVision AI: ملف المذاكرة", rtl=True, bold=True, size=22, color=ABYSS, after=0)
    para(d, "شرح المشروع خطوة بخطوة: عملنا إيه، والنتايج، ومعنى كل مصطلح", rtl=True, size=12, color=MUTED, after=6)

    heading(d, "1. فكرة المشروع في سطرين", rtl=True)
    rich(d, [("عايزين نعرف: صورة تحت المية فيها مرجان قد إيه؟ ", True),
             ("الموديل بيبص على كل بكسل ويقول: مرجان (1) ولا مش مرجان (0). بعد كده بنحسب نسبة التغطية = بكسلات "
              "المرجان ÷ كل البكسلات × 100. ده بيقيس المرجان الظاهر بس، مش صحته ولا ابيضاضه ولا نوعه.", False)], rtl=True)

    heading(d, "2. البيانات (CoralscapesV2)", rtl=True)
    for t_, b_ in [("المصدر: ", "داتا حقيقية من البحر الأحمر على Hugging Face، رخصتها Apache-2.0، ولازم نذكر المصدر."),
                   ("الحجم: ", "2,433 صورة مقاس 1024×2048، وكل صورة ليها mask فيه 95 نوع (class)."),
                   ("التقسيم الرسمي: ", "تدريب 1,790، Validation 170، Test 473. صور الـ test من 5 أماكن غوص الموديل ما شافهاش خالص."),
                   ("التصنيف الثنائي: ", "44 نوع (مرجان حي + مرجان مبيّض) = 1، والباقي = 0، والبكسلات من غير تعليم بنتجاهلها."),
                   ("عدم توازن: ", "المرجان حوالي 25% من بكسلات التدريب و14% في الـ test، والخلفية هي الأغلبية.")]:
        rich(d, [(t_, True), (b_, False)], rtl=True, bullet=True)

    heading(d, "3. الـ Pipeline (اللي مشينا عليه)", rtl=True)
    image(d, F / "pipeline.png", 17.0, "شكل 1: خطوات المشروع من الداتا لحد الـ app.", rtl=True)
    steps = [
        ("التحقق من الداتا: ", "سكريبت راجع كل ملف (المقاسات، أرقام الـ classes، التكرار، والتسريب بين الأماكن)، والنتيجة PASS."),
        ("تجهيز الصور: ", "تصغير لـ 512×1024 مرة واحدة، وبعدين 256×512 للموديل، مع Normalization. الـ mask بيتصغّر بطريقة nearest علشان الأرقام ما تتلخبطش."),
        ("Augmentation: ", "على صور التدريب بس: قلب أفقي ورأسي، لف لحد 15 درجة، إضاءة وألوان، وقص عشوائي. الصورة والـ mask بيتغيروا مع بعض."),
        ("Baseline: ", "Otsu، طريقة كلاسيكية من غير تعلّم، علشان نعرف الـ deep learning زوّد قد إيه."),
        ("موديلين: ", f"U-Net من الصفر ({EFF['unet']['params'] / 1e6:.1f} مليون parameter)، وU-Net بـ Encoder ResNet34 متدرّب مسبقًا ({EFF['resnet34_unet']['params'] / 1e6:.1f} مليون). نفس الداتا ونفس الإعدادات بالظبط."),
        ("Loss: ", f"قارنّا BCE ({LOSS['bce']['best_val_iou']:.3f}) مع BCE+Dice ({LOSS['bce_dice']['best_val_iou']:.3f}) على الـ validation، وBCE+Dice كسبت."),
        ("الاختيار: ", "العتبة والموديل اتختاروا من الـ validation بس، والـ test اتقاس مرة واحدة في الآخر (من غير غش)."),
        ("الـ App: ", "ترفع صورة، تاخد الـ mask بنفس مقاسها الأصلي، ونسبة التغطية، وعدد المناطق، والوقت." + (f" اللينك: {SPACE_URL}" if SPACE_URL else "")),
    ]
    for t_, b_ in steps:
        rich(d, [(t_, True), (b_, False)], rtl=True, bullet=True, after=2)
    page_break(d)

    heading(d, "4. النتايج (على 473 صورة test)", rtl=True)
    rows = [["المقياس", "Otsu", "U-Net من الصفر", "ResNet34-U-Net (النهائي)"]]
    for k, lab in (("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"), ("recall", "Recall"), ("accuracy", "Accuracy")):
        rows.append([lab, f"{B[k]['mean']:.3f}", f"{m('unet', k):.3f}", f"{m('resnet34_unet', k):.3f}"])
    rows.append(["خطأ تقدير التغطية", f"{COV['baseline']:.1f} نقطة", f"{COV['unet']:.1f} نقطة", f"{COV['resnet34_unet']:.1f} نقطة"])
    rows.append(["الوقت على CPU", "-", f"{EFF['unet']['cpu_latency_ms_median']:.0f} ms", f"{EFF['resnet34_unet']['cpu_latency_ms_median']:.0f} ms"])
    table(d, rows, [4.4, 3.0, 4.2, 5.4], rtl=True)
    para(d, after=2, rtl=True)
    for t_, b_ in [
        ("الموديل النهائي ResNet34-U-Net: ", f"الـ IoU طلع من {m('unet', 'iou'):.3f} لـ {m(FINAL, 'iou'):.3f}، وخطأ التغطية نزل من {COV['unet']:.1f} لـ {COV[FINAL]:.1f} نقطة. اتختار على الـ validation ({TUNE[FINAL]['val_iou_tuned']:.3f} مقابل {TUNE['unet']['val_iou_tuned']:.3f})، وكمان أسرع على الـ CPU."),
        ("ليه الـ pre-training فرق: ", "الـ Encoder اتعلّم الحواف والألوان والملمس من ملايين الصور قبل كده، فبيحتاج داتا أقل علشان يفهم المرجان."),
        ("ليه الـ Accuracy مضللة: ", f"موديل بيقول \"مفيش مرجان\" دايمًا بياخد Accuracy {T['all_background_accuracy']['per_image_mean']:.3f} وهو ما لقطش ولا بكسل مرجان! علشان كده بنعتمد على IoU وDice."),
        ("الأماكن الجديدة: ", "الموديل النهائي كسب في الـ 5 أماكن اللي ما شافهاش."),
        ("أكتر غلطة: ", "المرجان الأبيض (المبيّض) أقل من 1% من بيانات التدريب، فساعات بيفوته بالكامل."),
    ]:
        rich(d, [(t_, True), (b_, False)], rtl=True, bullet=True, after=2)
    image(d, F / "metrics_baseline_vs_unet.png", 14.0, "شكل 2: مقارنة المقاييس على نفس صور الـ test.", rtl=True)

    heading(d, "5. القيود (لازم تقولها في المناقشة)", rtl=True)
    rich(d, [("", False), ("التغطية نسبة من الصورة، مش مساحة بالمتر؛ الـ validation بيشارك مكان واحد مع التدريب؛ seed واحد لكل تجربة؛ "
              "التدريب وقف عند 40 epoch والموديلات كانت لسه بتتحسن؛ والداتا من البحر الأحمر بس.", False)], rtl=True)
    page_break(d)

    heading(d, "6. قاموس المصطلحات", rtl=True)
    table(d, [["المصطلح", "يعني إيه ببساطة"]] + [[a, b] for a, b in GLOSSARY], [4.6, 12.4], rtl=True, size=9)
    out = ROOT / "docs" / "CoralVision_AI_Study_Guide_AR.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    print(build_en())
    print(build_ar())
