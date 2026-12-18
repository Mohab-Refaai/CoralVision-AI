"""Build a 2-page summary: page 1 Arabic, page 2 the same page in English.

    python scripts/build_one_pager.py  -> docs/CoralVision_AI_One_Page_Summary.docx
Numbers come from reports/test_results.json and reports/deployment.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_documents as bd  # noqa: E402  (reuses helpers and loaded results)
from docx.shared import Pt  # noqa: E402

T, B, TP, COV, TUNE, EFF, LOSS = bd.T, bd.B, bd.TP, bd.COV, bd.TUNE, bd.EFF, bd.LOSS
F = bd.FINAL
URL = bd.APP_URL or "(not deployed)"
GH = "github.com/Mohab-Refaai/CoralVision-AI"


def m(a, k):
    return TP[a][k]["mean"]


STEPS_EN = [
    ("1. Dataset", "CoralscapesV2: 2,433 Red Sea photos with pixel masks (95 classes), official train/val/test split.",
     "Real, licensed (Apache-2.0) data; test sites are never seen in training."),
    ("2. Validate & label", "Checked every file; coral = alive + bleached (44 classes) = 1, rest = 0, unlabeled ignored.",
     "No hidden data errors; the model learns exactly what we measure."),
    ("3. Explore", f"Coral is {bd.pct(bd.TRAIN_CORAL)} of train pixels and {bd.pct(bd.TEST_CORAL)} of test pixels.",
     "Shows the imbalance, so we judge with IoU/Dice, not accuracy."),
    ("4. Baseline", f"Otsu colour threshold, no learning: test IoU {B['iou']['mean']:.3f}.",
     "A reference: proves deep learning adds real value."),
    ("5. Preprocess", "Resize to 256x512, normalise, augment (flips, rotation, colour) on train only.",
     "Fits a 4 GB GPU, avoids leakage, makes the model robust."),
    ("6. U-Net models", f"U-Net from scratch ({EFF['unet']['params'] / 1e6:.1f} M) and U-Net with a pre-trained ResNet34 encoder ({EFF['resnet34_unet']['params'] / 1e6:.1f} M).",
     "Encoder-decoder with skip connections gives sharp pixel masks."),
    ("7. Train & choose", f"BCE vs BCE+Dice (val IoU {LOSS['bce']['best_val_iou']:.3f} vs {LOSS['bce_dice']['best_val_iou']:.3f}); threshold and model chosen on validation.",
     "Fair choices; the test set is used only once."),
    ("8. Evaluate", "Confusion matrix, IoU, Dice, precision, recall, error maps, per-site results.",
     "Shows where and why the model fails."),
    ("9. App", f"Upload a photo, get mask, coverage %, regions, time; live at {URL}.",
     "Anyone can use the model in a few seconds."),
]
STEPS_AR = [
    ("1. البيانات", "CoralscapesV2: 2,433 صورة من البحر الأحمر بأقنعة لكل بكسل (95 فئة)، وتقسيم رسمي تدريب/تحقق/اختبار.",
     "بيانات حقيقية مرخّصة (Apache-2.0)، ومواقع الاختبار لم يرها النموذج."),
    ("2. التحقق والتصنيف", "فحصنا كل ملف؛ المرجان (حي + مبيَّض، 44 فئة) = 1، والباقي = 0، وغير المعلَّم يُتجاهل.",
     "لا أخطاء مخفية، والنموذج يتعلم بالضبط ما نقيسه."),
    ("3. الاستكشاف", f"المرجان {bd.pct(bd.TRAIN_CORAL)} من بكسلات التدريب و{bd.pct(bd.TEST_CORAL)} من الاختبار.",
     "يوضح عدم التوازن، لذلك نقيس بـ IoU وDice وليس الدقة."),
    ("4. خط الأساس", f"عتبة Otsu اللونية بدون تعلم: IoU {B['iou']['mean']:.3f} على الاختبار.",
     "مرجع يثبت أن التعلم العميق يضيف قيمة حقيقية."),
    ("5. التجهيز", "تصغير إلى 256×512، تطبيع، وزيادة بيانات (قلب، تدوير، ألوان) للتدريب فقط.",
     "يناسب GPU بذاكرة 4GB، يمنع التسريب، ويجعل النموذج أقوى."),
    ("6. نماذج U-Net", f"U-Net من الصفر ({EFF['unet']['params'] / 1e6:.1f} مليون) وU-Net بمُرمِّز ResNet34 مدرَّب مسبقًا ({EFF['resnet34_unet']['params'] / 1e6:.1f} مليون).",
     "مُرمِّز وفاك ترميز بوصلات تخطي يعطي أقنعة حادة بدقة البكسل."),
    ("7. التدريب والاختيار", f"BCE مقابل BCE+Dice (IoU التحقق {LOSS['bce']['best_val_iou']:.3f} مقابل {LOSS['bce_dice']['best_val_iou']:.3f})؛ العتبة والنموذج اختيرا على التحقق.",
     "اختيارات عادلة؛ بيانات الاختبار استُخدمت مرة واحدة."),
    ("8. التقييم", "مصفوفة الالتباس، IoU، Dice، الدقة الإيجابية، الاستدعاء، خرائط الأخطاء، ونتائج كل موقع.",
     "يوضح أين ولماذا يخطئ النموذج."),
    ("9. التطبيق", f"ارفع صورة لتحصل على القناع ونسبة التغطية وعدد المناطق والزمن؛ مباشر على {URL}.",
     "أي شخص يستخدم النموذج خلال ثوانٍ."),
]


ARCH_EN = [
    ["Encoder", "4 stages, each 2 x (Conv 3x3 + BatchNorm + ReLU) then MaxPool 2x2; channels 32 -> 64 -> 128 -> 256, size halves each stage.",
     "Learns WHAT is in the image (texture, shape); each stage sees a larger area."],
    ["Bottleneck", "Deepest block: 512 channels at 16x32.", "Most context, least spatial detail."],
    ["Decoder", "4 stages: transposed conv 2x2 (size x2), concatenate the skip, then 2 x Conv 3x3.",
     "Rebuilds a full-resolution mask: WHERE the coral is."],
    ["Skip connections", "Copy each encoder map to the decoder stage of the same size.",
     "Sharp boundaries; short path for gradients."],
    ["Padding 'same'", "P=1 keeps the size: ⌊(N − 3 + 2) / 1⌋ + 1 = N.", "No cropping before concatenation; mask = input size."],
    ["Output layer", f"1 channel of logits; sigmoid + threshold {TUNE[F]['best_threshold']:.2f} at inference.",
     "Binary task (coral / not coral); BCEWithLogits is numerically stable."],
    ["Final variant", f"Encoder replaced by ResNet34 pre-trained on ImageNet ({EFF['resnet34_unet']['params'] / 1e6:.1f} M vs {EFF['unet']['params'] / 1e6:.1f} M parameters).",
     f"Already knows edges and textures: test IoU {m('unet', 'iou'):.3f} -> {m(F, 'iou'):.3f}."],
]
ARCH_AR = [
    ["المُرمِّز (Encoder)", "4 مراحل، كل مرحلة 2 × (Conv 3×3 + BatchNorm + ReLU) ثم MaxPool 2×2؛ القنوات 32 ← 64 ← 128 ← 256 والمقاس ينتصف كل مرحلة.",
     "يتعلم ماذا يوجد في الصورة (الملمس والشكل)؛ وكل مرحلة ترى مساحة أكبر."],
    ["عنق الزجاجة (Bottleneck)", "أعمق كتلة: 512 قناة عند مقاس 16×32.", "أكبر سياق وأقل تفاصيل مكانية."],
    ["فاك الترميز (Decoder)", "4 مراحل: التفاف منقول 2×2 (يضاعف المقاس)، ثم ضمّ وصلة التخطي، ثم 2 × Conv 3×3.",
     "يعيد بناء قناع بالدقة الكاملة: أين يوجد المرجان."],
    ["وصلات التخطي (Skip)", "تنسخ كل خريطة من المُرمِّز إلى مرحلة فاك الترميز بنفس المقاس.",
     "حواف حادة وطريق قصير للتدرجات."],
    ["حشو 'same'", "P=1 يحافظ على المقاس: ⌊(N − 3 + 2) / 1⌋ + 1 = N.", "لا قصّ قبل الضمّ؛ والقناع بمقاس الدخل."],
    ["طبقة الخرج", f"قناة واحدة من الـ logits؛ sigmoid وعتبة {TUNE[F]['best_threshold']:.2f} وقت الاستدلال.",
     "مهمة ثنائية (مرجان / ليس مرجانًا)؛ وBCEWithLogits مستقرة عدديًا."],
    ["النسخة النهائية", f"استبدال المُرمِّز بـ ResNet34 مدرَّب مسبقًا على ImageNet ({EFF['resnet34_unet']['params'] / 1e6:.1f} مليون مقابل {EFF['unet']['params'] / 1e6:.1f} مليون معامل).",
     f"يعرف الحواف والملمس مسبقًا: IoU الاختبار {m('unet', 'iou'):.3f} ← {m(F, 'iou'):.3f}."],
]


def page(d, lang: str) -> None:
    ar = lang == "ar"
    bd.para(d, "CoralVision AI: " + ("ملخص المشروع في صفحة" if ar else "the project on one page"), rtl=ar, bold=True,
            size=17, color=bd.ABYSS, after=3)
    bd.rich(d, [(("المشكلة: " if ar else "The problem: "), True), (
        ("الشعاب المرجانية مهددة، ونسبة المرجان الحي في الصورة (التغطية) هي أهم مؤشر لحالتها، لكن حسابها يدويًا بطيء جدًا. "
         "نريد نموذجًا يحدد كل بكسل مرجان في صورة تحت الماء ويحسب النسبة تلقائيًا. نستخدم التقسيم (Segmentation) وليس "
         "الكشف بالمربعات (YOLO) لأن المرجان شكله غير منتظم، والمربع يضيف رملًا وصخرًا فتكبر النسبة خطأً.") if ar else
        ("Coral reefs are under threat; live coral coverage (share of the photo) is the key health indicator, but "
         "measuring it by hand is slow. Our model marks every coral pixel in an underwater photo and computes coverage "
         "automatically. Segmentation, not box detection (YOLO): coral has no regular shape, so boxes add sand and rock "
         "and inflate coverage."), False)], rtl=ar, after=4)
    bd.sub(d, "البايبلاين: ماذا فعلنا ولماذا" if ar else "The pipeline: what we did and why it matters", rtl=ar)
    head = ["الخطوة", "ماذا فعلنا", "لماذا مهم"] if ar else ["Step", "What we did", "Why it matters"]
    rows = [head] + [list(s) for s in (STEPS_AR if ar else STEPS_EN)]
    bd.table(d, rows, [3.0, 8.4, 5.6], rtl=ar, size=8.5)
    bd.sub(d, "معمارية U-Net وخصائصها" if ar else "The U-Net architecture and its properties", rtl=ar)
    ah = ["الجزء", "ماذا يفعل", "الخاصية / لماذا"] if ar else ["Part", "What it does", "Property / why"]
    bd.table(d, [ah] + (ARCH_AR if ar else ARCH_EN), [3.0, 8.0, 6.0], rtl=ar, size=8.5)
    bd.sub(d, "النتائج (473 صورة اختبار من 5 مواقع جديدة)" if ar else "Results (473 test images from 5 unseen sites)", rtl=ar)
    rh = (["", "Otsu", "U-Net من الصفر", "ResNet34-U-Net (النهائي)"] if ar else
          ["", "Otsu baseline", "U-Net (scratch)", "ResNet34-U-Net (final)"])
    rr = [rh,
          ["IoU", f"{B['iou']['mean']:.3f}", f"{m('unet', 'iou'):.3f}", f"{m(F, 'iou'):.3f}"],
          ["Dice", f"{B['dice']['mean']:.3f}", f"{m('unet', 'dice'):.3f}", f"{m(F, 'dice'):.3f}"],
          ["Precision", f"{B['precision']['mean']:.3f}", f"{m('unet', 'precision'):.3f}", f"{m(F, 'precision'):.3f}"],
          ["Recall", f"{B['recall']['mean']:.3f}", f"{m('unet', 'recall'):.3f}", f"{m(F, 'recall'):.3f}"],
          [("خطأ التغطية (نقطة مئوية)" if ar else "Coverage error (pp)"), f"{COV['baseline']:.1f}", f"{COV['unet']:.1f}", f"{COV[F]:.1f}"],
          [("زمن الصورة على CPU" if ar else "CPU time per image"), "-", f"{EFF['unet']['cpu_latency_ms_median']:.0f} ms",
           f"{EFF[F]['cpu_latency_ms_median']:.0f} ms"]]
    bd.table(d, rr, [4.6, 3.6, 4.0, 4.8], rtl=ar, size=9)
    pts = ([("الخلاصة: ", "النموذج النهائي ضاعف IoU تقريبًا مقارنة بـ U-Net من الصفر، وتقديره للتغطية يخطئ بحوالي "
             f"{COV[F]:.1f} نقطة فقط. الدقة (Accuracy) مضللة هنا: نموذج لا يرى أي مرجان يحصل على "
             f"{T['all_background_accuracy']['per_image_mean']:.2f}، لذلك نعتمد IoU كمقياس أساسي."),
            ("القيود: ", "التغطية نسبة من الصورة وليست مساحة بالمتر، والمرجان الأبيض المبيَّض أصعب حالة لأنه نادر في التدريب."),
            ("الروابط: ", f"التطبيق {URL} · الكود {GH}")]
           if ar else
           [("Bottom line: ", f"the final model almost doubles IoU over the scratch U-Net, and its coverage estimate is off by only "
             f"about {COV[F]:.1f} points. Accuracy is misleading here: a model that sees no coral scores "
             f"{T['all_background_accuracy']['per_image_mean']:.2f}, so IoU is our main metric."),
            ("Limits: ", "coverage is a share of the image, not an area in m²; white bleached coral is the hardest case because it is rare in training."),
            ("Links: ", f"app {URL} · code {GH}")])
    for h, b in pts:
        bd.rich(d, [(h, True), (b, False)], rtl=ar, bullet=True, after=2)


def main() -> Path:
    d = bd.new_doc(rtl=True)
    d.styles["Normal"].font.size = Pt(10.5)
    page(d, "ar")
    bd.page_break(d)
    page(d, "en")
    out = bd.ROOT / "docs" / "CoralVision_AI_One_Page_Summary.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    print(main())
