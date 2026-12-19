"""Build notebooks/CoralVision_AI_Walkthrough.ipynb: an explained, line-by-line commented code walkthrough.

Every code cell is preceded by a card (English + Arabic) saying what the cell does, why it matters and which output to
expect; every code line carries a comment "what it does -> why it matters".

    python scripts/build_notebook.py          # writes the notebook and executes it (outputs saved)
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_code import CODE  # noqa: E402  (hand-commented cell code: WHAT | WHY on every line)
from notebook_code_extra import (COMPARE_CODE, CONFUSION_CODE, LOOP_CODE, RESNET_CODE,  # noqa: E402
                                 RESNET_TRAIN_CODE, SIDE_CODE, TABLES_CODE, THRESHOLD_CODE)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "CoralVision_AI_Walkthrough.ipynb"
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def esc(t: str) -> str:
    """Escape '|' so it does not break the markdown table."""
    return t.replace("|", "\\|")


def step(title: str, what: str, why: str, output: str, what_ar: str, why_ar: str, output_ar: str, src: str) -> None:
    """A section: title, a what/why/output card in English and Arabic, then the commented code."""
    md(f"""
## {title}

| | |
|---|---|
| **What this cell does** | {esc(what)} |
| **Why it matters** | {esc(why)} |
| **Output you will see** | {esc(output)} |

<div dir="rtl">

| | |
|---|---|
| **الخلية دي بتعمل إيه** | {esc(what_ar)} |
| **ليه مهمة** | {esc(why_ar)} |
| **هتطلّع إيه (الـ output)** | {esc(output_ar)} |

</div>
""")
    cells.append(nbf.v4.new_code_cell(src.strip()))


md("""
# CoralVision AI: code walkthrough

**Underwater coral reef segmentation and coverage analysis with U-Net.**
The notebook follows the pipeline: data → labels → exploration → preprocessing → baseline → U-Net → final model →
losses → metrics → training → results → inference → deployment.

**How to read it:** before each code cell, a card says *what the cell does*, *why it matters* and *what output it
prints*. Inside the code, every line ends with a comment `# WHAT: what this line does | WHY: why it is needed`. Section 10 defines every metric and loss, and the lines that compute them repeat the formula.

<div dir="rtl">

**إزاي تقرأ النوتبوك:** قبل كل خلية كود فيه جدول صغير بيقول الخلية بتعمل إيه، وليه مهمة، وهتطلّع إيه. وجوه الكود كل سطر عليه تعليق
بالشكل ده: <code># WHAT: السطر بيعمل إيه | WHY: ليه محتاجينه</code>. وقسم 10 فيه تعريف كل مقياس وكل loss، والسطور اللي بتحسبهم مكتوب جنبها المعادلة. النتايج المعروضة هي النتايج الحقيقية المحفوظة من التدريب، ومفيش تدريب تقيل بيتعاد هنا.

</div>

- Live app: https://coralvision-ai.streamlit.app
- Code: https://github.com/Mohab-Refaai/CoralVision-AI
""")

# 1 ---------------------------------------------------------------------------------------------
step("1. Setup",
     "Imports the libraries, finds the project folder, fixes the random seed and picks GPU or CPU.",
     "Everything later depends on these imports; the fixed seed makes results reproducible.",
     "Two lines: the project path and the device (cuda or cpu) with the PyTorch version.",
     "بتستورد المكتبات، وبتحدد فولدر المشروع، وبتثبّت الـ seed، وبتختار GPU أو CPU.",
     "كل الخلايا اللي بعدها معتمدة عليها، والـ seed الثابت بيخلّي النتايج تتكرر بالظبط.",
     "سطرين: مكان المشروع، والجهاز (cuda أو cpu) مع نسخة PyTorch.",
     CODE[0])

# 2 ---------------------------------------------------------------------------------------------
step("2. The dataset: CoralscapesV2",
     "Reads the saved report of our dataset-validation script and prints the size of each official split.",
     "Proves the data is complete and correct, and shows the test sites never appear in training (no leakage).",
     "PASS, then images / dive sites / unlabeled % for train, validation and test, then the site overlap check.",
     "بتقرا تقرير سكريبت التحقق من الداتا وبتطبع حجم كل تقسيم رسمي.",
     "بتثبت إن الداتا كاملة وسليمة، وإن أماكن الـ test مش موجودة في التدريب (مفيش تسريب).",
     "كلمة PASS، وبعدها عدد الصور والأماكن ونسبة البكسلات من غير تعليم لكل تقسيم، ثم فحص تداخل الأماكن.",
     CODE[1])

# 3 ---------------------------------------------------------------------------------------------
step("3. From 95 classes to a binary mask",
     "Shows how the 95 fine classes become coral = 1, not coral = 0, unlabeled = 255 (ignore), with a lookup table.",
     "This defines exactly what the model learns and what the app measures; ignoring unlabeled pixels avoids wrong labels.",
     "Class counts per group (alive 25, bleached 19, dead 20, algae-covered 7), 44 coral classes, then a small mask before and after.",
     "بتوضح إزاي الـ 95 نوع بيبقوا مرجان = 1، ومش مرجان = 0، ومن غير تعليم = 255 (تجاهل)، باستخدام جدول تحويل.",
     "دي بتحدد بالظبط الموديل بيتعلم إيه والـ app بيقيس إيه، وتجاهل البكسلات من غير تعليم بيمنع labels غلط.",
     "عدد الأنواع في كل مجموعة، وإن المرجان 44 نوع، وبعدين mask صغير قبل التحويل وبعده.",
     CODE[2])

# 4 ---------------------------------------------------------------------------------------------
step("4. Data exploration: class balance",
     "Computes the coral share of labelled pixels in each split and shows the pixel-balance figure.",
     "Coral is the minority class, so accuracy would look good even for a bad model: this is why we use IoU/Dice and a Dice loss.",
     "Coral ≈ 24.7% (train), 13.7% (validation), 14.2% (test) of labelled pixels, then a bar chart of coral / background / unlabeled.",
     "بتحسب نسبة المرجان من البكسلات المتعلّم عليها في كل تقسيم، وبتعرض رسمة التوازن.",
     "المرجان أقلية، فالـ accuracy هتطلع عالية حتى لو الموديل وحش، وعلشان كده بنستخدم IoU وDice وDice loss.",
     "المرجان حوالي 24.7% في التدريب و13.7% في الـ validation و14.2% في الـ test، وبعدها رسمة أعمدة للمرجان والخلفية وغير المعلّم.",
     CODE[3])

# 5 ---------------------------------------------------------------------------------------------
step("5. Preprocessing and synchronized augmentation",
     "Applies the exact preprocessing used in training and in the app to a sample photo, then shows 3 random augmentations "
     "applied to an image and a mask together.",
     "Same preprocessing everywhere avoids train/serve mismatch; augmenting image and mask together keeps labels aligned and "
     "makes the model robust to new sites.",
     "Original size (1024, 2048, 3), network input (3, 256, 512) with mean ≈ −0.16 and std ≈ 0.9 (close to 0 and 1), then a 2×3 grid of augmented images (top) "
     "with their aligned masks (bottom).",
     "بتطبّق نفس التجهيز بتاع التدريب والـ app على صورة، وبعدين بتعرض 3 augmentations عشوائية على صورة وmask مع بعض.",
     "نفس التجهيز في كل مكان بيمنع اختلاف التدريب عن الاستخدام، وتغيير الصورة والـ mask مع بعض بيخلّي التعليم مظبوط والموديل أقوى.",
     "المقاس الأصلي (1024, 2048, 3)، ودخل الشبكة (3, 256, 512) بمتوسط حوالي −0.16 وانحراف حوالي 0.9 (قريبين من 0 و1)، وبعدها شبكة صور فوق والـ masks تحتها.",
     CODE[4])

# 6 ---------------------------------------------------------------------------------------------
step("6. Classical baseline: Otsu thresholding",
     "Runs the non-learning baseline (one colour feature + Otsu threshold) on the sample and prints its real test-set score.",
     "A baseline shows how much deep learning really adds; its weakness (no context) explains why we need a U-Net.",
     "The share of the image Otsu calls coral (far too much), the baseline test IoU 0.197 and precision 0.214, then the photo next to the Otsu mask.",
     "بتشغّل الـ baseline اللي من غير تعلّم (قناة لون + عتبة Otsu) على الصورة، وبتطبع نتيجته الحقيقية على الـ test.",
     "الـ baseline بيوضح الـ deep learning زوّد قد إيه، وعيبه (مفيش سياق) بيشرح ليه محتاجين U-Net.",
     "نسبة الصورة اللي Otsu اعتبرها مرجان (كتير جدًا)، وIoU الـ test 0.197 وprecision 0.214، وبعدها الصورة جنب الـ mask بتاعه.",
     CODE[5])

# 7 ---------------------------------------------------------------------------------------------
step("7. The U-Net architecture (from scratch)",
     "Defines the full U-Net: DoubleConv blocks, the encoder with max-pooling, the bottleneck, the decoder with transposed "
     "convolutions and skip connections, and a 1-channel output. Then counts the parameters and checks they equal the trained model.",
     "This is the core of the project: the encoder learns WHAT is in the image, the decoder rebuilds WHERE it is, and the skips "
     "keep boundaries sharp.",
     "One line: parameters: 7,763,041 (identical to src/models/unet.py, checked with an assert).",
     "بتعرّف الـ U-Net كامل: بلوكات DoubleConv، والـ Encoder بالـ max pooling، والـ Bottleneck، والـ Decoder بالـ transposed conv "
     "والـ skip connections، وخرج بقناة واحدة. وبعدين بتعدّ الـ parameters وبتتأكد إنها نفس الموديل المتدرب.",
     "ده قلب المشروع: الـ Encoder بيتعلم إيه اللي في الصورة، والـ Decoder بيرجّع مكانه فين، والـ skip بتخلّي الحواف حادة.",
     "سطر واحد: parameters: 7,763,041 (نفس موديل التدريب بالظبط، ومتأكدين منه بـ assert).",
     CODE[6])

# 8 ---------------------------------------------------------------------------------------------
step("8. Checking every output shape",
     "Checks the shape formula Output = ⌊(N − K + 2P) / S⌋ + 1 by hand, then runs a dummy image through the U-Net and records "
     "the real output shape of every block with forward hooks.",
     "This answers the project question on layer shapes and proves the design: conv keeps the size, pooling halves it, "
     "transposed conv doubles it, and the output has the input size.",
     "conv 3x3: 256 | maxpool: 128 | transposed conv: 32, then encoder1 (1, 32, 256, 512) ... bottleneck (1, 512, 16, 32) ... "
     "head (1, 1, 256, 512).",
     "بتتأكد من معادلة المقاس ⌊(N−K+2P)/S⌋+1 بالحساب، وبعدين بتعدّي صورة وهمية على الـ U-Net وبتسجّل مقاس خرج كل بلوك.",
     "دي إجابة سؤال جدول الطبقات، وبتثبت التصميم: الـ conv بيحافظ على المقاس، والـ pooling بيقسمه نصين، والـ transposed conv "
     "بيضاعفه، والخرج بنفس مقاس الدخل.",
     "conv 3x3: 256 | maxpool: 128 | transposed conv: 32، وبعدها مقاس كل بلوك من encoder1 لحد head (1, 1, 256, 512).",
     CODE[7])

# 9 ---------------------------------------------------------------------------------------------
step("9. The final model: U-Net with a pre-trained ResNet34 encoder (full code)",
     "Writes out the complete ResNet34-U-Net (ResNet34 encoder from torchvision + a U-Net decoder with 5 up-steps and skip "
     "connections), checks it is identical to the trained class, and measures the output shape of every encoder AND decoder block.",
     "This is the model used in the app. Its encoder was pre-trained on ImageNet, so it already knows edges and textures, which "
     "raised test IoU from 0.302 (standard U-Net) to 0.522.",
     "ResNet34-U-Net parameters: 24,349,441, then 11 rows: stem (1, 64, 128, 256), layer1 ... layer4 (bottleneck) (1, 512, 8, 16), "
     "decoder1 (1, 256, 16, 32) ... decoder5 (1, 16, 256, 512), head (1, 1, 256, 512).",
     "بتكتب كود الـ ResNet34-U-Net كامل (Encoder هو ResNet34 من torchvision + Decoder فيه 5 مراحل طلوع وskip connections)، "
     "وبتتأكد إنه نفس الموديل المتدرّب، وبتقيس مقاس خرج كل بلوك في الـ Encoder والـ Decoder.",
     "ده الموديل اللي في الـ app. الـ Encoder بتاعه متدرّب على ImageNet فعارف الحواف والملمس، وده رفع الـ IoU من 0.302 لـ 0.522.",
     "عدد الـ parameters 24,349,441، وبعدها 11 سطر: من stem (1, 64, 128, 256) لحد layer4 (1, 512, 8, 16)، ثم decoder1 لحد "
     "decoder5 (1, 16, 256, 512)، ثم head (1, 1, 256, 512).",
     RESNET_CODE)


md("""
## 10. Definitions: the metrics and losses used in this project
Every metric is computed **per image on labelled pixels only** (unlabeled = ignored), then averaged over the test images.
Coral is the positive class.

| Term | Formula | What it means | In our project |
|---|---|---|---|
| **TP** (true positive) | predicted coral & truly coral | coral correctly found | green-blue in the error maps |
| **FP** (false positive) | predicted coral & truly background | false alarm | orange in the error maps |
| **FN** (false negative) | predicted background & truly coral | coral missed | violet in the error maps |
| **TN** (true negative) | predicted background & truly background | background correctly left out | the largest group (background dominates) |
| **Accuracy** | (TP + TN) / (TP + FP + FN + TN) | share of all pixels that are right | misleading here: predicting "no coral" everywhere already scores 0.858 |
| **Precision** | TP / (TP + FP) | of the pixels called coral, how many really are | low precision = many false alarms (Otsu: 0.214) |
| **Recall** (sensitivity) | TP / (TP + FN) | of the real coral, how much was found | low recall = coral is missed |
| **Specificity** | TN / (TN + FP) | of the real background, how much was kept as background | high for every model because background is easy |
| **IoU** (Jaccard index) | TP / (TP + FP + FN) = overlap ÷ union | how well predicted and true coral overlap, ignoring TN | **our main metric** (final model 0.522) |
| **Dice** (F1 score) | 2·TP / (2·TP + FP + FN) = 2·IoU / (1 + IoU) | overlap measured against the average size of both masks | always ≥ IoU; never compare a Dice with an IoU |
| **BCE loss** | −[y·log p + (1 − y)·log(1 − p)] averaged over pixels | penalises every pixel separately | dominated by the many easy background pixels |
| **Dice loss** | 1 − soft Dice (computed on probabilities) | penalises poor overlap directly | insensitive to the coral / background ratio |
| **Jaccard loss** | 1 − soft IoU | like Dice loss but stricter | always ≥ Dice loss, so it penalises errors harder |
| **BCE + Dice** | BCE + 1.0 × Dice loss | stable per-pixel gradients + overlap | the loss that won on validation (IoU 0.332 vs 0.308) |

<div dir="rtl">

| المصطلح | المعادلة | معناه | في مشروعنا |
|---|---|---|---|
| **TP** | توقع مرجان والحقيقة مرجان | مرجان اتلقط صح | اللون الأخضر المزرق في خرايط الأخطاء |
| **FP** | توقع مرجان والحقيقة خلفية | إنذار كاذب | اللون البرتقاني |
| **FN** | توقع خلفية والحقيقة مرجان | مرجان فات الموديل | اللون البنفسجي |
| **TN** | توقع خلفية والحقيقة خلفية | خلفية صح | أكبر مجموعة لأن الخلفية هي الأغلبية |
| **Accuracy** | (TP + TN) ÷ كل البكسلات | نسبة البكسلات الصح كلها | مضللة: موديل بيقول "مفيش مرجان" بياخد 0.858 |
| **Precision** | TP ÷ (TP + FP) | من اللي قال عليه مرجان، كام صح فعلًا | لو قليلة يبقى فيه إنذارات كاذبة كتير (Otsu: 0.214) |
| **Recall** | TP ÷ (TP + FN) | من المرجان الحقيقي، لقط كام | لو قليلة يبقى بيفوّت مرجان |
| **Specificity** | TN ÷ (TN + FP) | من الخلفية الحقيقية، عرف كام إنها خلفية | عالية عند كل الموديلات لأن الخلفية سهلة |
| **IoU (Jaccard)** | TP ÷ (TP + FP + FN) = التقاطع ÷ الاتحاد | قد إيه التوقع والحقيقة متداخلين، من غير TN | **المقياس الأساسي عندنا** (0.522) |
| **Dice** | 2TP ÷ (2TP + FP + FN) = 2·IoU ÷ (1 + IoU) | التداخل مقارنة بمتوسط حجم الاتنين | دايمًا ≥ IoU، ومبنقارنهوش بـ IoU |
| **BCE loss** | متوسط −[y·log p + (1−y)·log(1−p)] | بيعاقب كل بكسل لوحده | بيتأثر بالخلفية الكتير |
| **Dice loss** | 1 − Dice | بيعاقب على ضعف التداخل مباشرة | مش بيتأثر بنسبة المرجان للخلفية |
| **Jaccard loss** | 1 − IoU | زي Dice loss بس أشد | دايمًا ≥ Dice loss |
| **BCE + Dice** | BCE + 1.0 × Dice loss | تدرّجات مستقرة + تداخل | الـ loss اللي كسب (0.332 مقابل 0.308) |

</div>
""")

# 10 --------------------------------------------------------------------------------------------
step("11. Losses: BCE, Dice and Jaccard",
     "Computes BCE, Dice loss and BCE+Dice on a tiny example (with an ignored pixel), then IoU / Jaccard loss and Dice / Dice loss.",
     "Shows why we added Dice (overlap, insensitive to class imbalance) and that Jaccard loss is always ≥ Dice loss (stronger penalty).",
     "BCE 0.395 | Dice loss 0.344 | BCE+Dice 0.739, then IoU 0.333 -> Jaccard loss 0.667 | Dice 0.500 -> Dice loss 0.500.",
     "بتحسب BCE وDice loss وBCE+Dice على مثال صغير فيه بكسل متجاهل، وبعدين IoU وJaccard loss وDice وDice loss.",
     "بتوضح ليه ضفنا Dice (بيقيس التداخل ومش بيتأثر بعدم التوازن)، وإن Jaccard loss دايمًا أكبر من Dice loss (عقاب أشد).",
     "BCE 0.395 | Dice loss 0.344 | BCE+Dice 0.739، وبعدها IoU 0.333 يعني Jaccard loss 0.667، وDice 0.500 يعني Dice loss 0.500.",
     CODE[9])

# 11 --------------------------------------------------------------------------------------------
step("12. Metrics and the Dice–IoU identity",
     "Uses the project's metric code on a toy prediction: confusion counts, then accuracy, precision, recall, specificity, IoU, Dice.",
     "This is exactly the code that produced the test results; it also verifies Dice = 2·IoU/(1+IoU), which the project asks us to check.",
     "Confusion(tp=2, fp=1, fn=1, tn=2), then six lines: each metric with its value, formula and meaning (IoU 0.500, Dice 0.667), then identity holds: True.",
     "بتستخدم كود المقاييس بتاع المشروع على توقع صغير: TP وFP وFN وTN، وبعدين accuracy وprecision وrecall وspecificity وIoU وDice.",
     "ده نفس الكود اللي طلّع نتايج الـ test، وبيتأكد من Dice = 2·IoU/(1+IoU) اللي المشروع طالب نتحقق منها.",
     "Confusion(tp=2, fp=1, fn=1, tn=2)، وبعدها 6 سطور: كل مقياس بقيمته ومعادلته ومعناه (IoU 0.500 وDice 0.667)، وبعدها identity holds: True.",
     CODE[10])

# 12 --------------------------------------------------------------------------------------------
step("13. One real training step: standard U-Net",
     "Loads 4 augmented training images (if the local data cache exists) and runs 3 optimisation steps of a fresh U-Net with BCE+Dice.",
     "Shows the 6 steps of training (zero gradients, forward, loss, backward, clip, update) that run thousands of times in the real training.",
     "step 0 / 1 / 2 with a decreasing loss (about 1.61 → 1.47; fixed seed, so it repeats up to a tiny GPU rounding difference in the last decimal). Without the cache, a note that it is missing.",
     "بتحمّل 4 صور تدريب (لو الـ cache موجود) وبتعمل 3 خطوات تدريب لـ U-Net جديد بـ BCE+Dice.",
     "بتوضح الـ 6 خطوات بتوع التدريب (تصفير الـ gradients، forward، loss، backward، clip، update) اللي بتتكرر آلاف المرات في التدريب الحقيقي.",
     "step 0 و1 و2 والـ loss بيقل (حوالي 1.61 لحد 1.47؛ الـ seed ثابت فالأرقام بتتكرر، ماعدا فرق صغير جدًا في آخر رقم عشري على الـ GPU). ولو الـ cache مش موجود هتطلع رسالة بكده.",
     CODE[11])

step("14. One real training step: ResNet34-U-Net",
     "Runs the same 3 training steps for the ResNet34-U-Net, starting from ImageNet weights, with ImageNet colour normalisation.",
     "Shows that training the final model is the same procedure; the only differences are the pre-trained encoder and the "
     "input normalisation (a fair comparison).",
     "step 0 / 1 / 2 with a decreasing loss (about 1.50 → 1.42). Without the data cache, a note that it is missing.",
     "بتعمل نفس الـ 3 خطوات تدريب للـ ResNet34-U-Net، بادئة من أوزان ImageNet، وبتوحيد ألوان ImageNet.",
     "بتوضح إن تدريب الموديل النهائي هو نفس الطريقة بالظبط، والفرق الوحيد هو الـ Encoder المتدرب مسبقًا وتوحيد الألوان (مقارنة عادلة).",
     "step 0 و1 و2 والـ loss بيقل (حوالي 1.50 لحد 1.42). ولو الـ cache مش موجود هتطلع رسالة بكده.",
     RESNET_TRAIN_CODE)

step("15. The training loop: validation, scheduler, early stopping, best model",
     "Runs the real training logic for 3 short epochs on 16 training and 8 validation images: train on all batches, measure "
     "validation IoU, update the learning-rate scheduler, keep the best weights, and count epochs for early stopping.",
     "This is the loop that ran for up to 40 epochs on all 1,790 training images (src/training/trainer.py). It explains how the "
     "best checkpoint was chosen by validation IoU, never by test.",
     "Three lines 'epoch N: train loss ... | val IoU ... | lr ...' (best epoch marked with *), the best demo IoU and a note. With only 16 images and 3 epochs the validation IoU stays near 0.05: the loop works, but real learning needs the full 40-epoch runs.",
     "بتشغّل منطق التدريب الحقيقي 3 epochs قصيرين على 16 صورة تدريب و8 validation: تدريب على كل الـ batches، قياس الـ IoU على "
     "الـ validation، تحديث الـ scheduler، الاحتفاظ بأحسن أوزان، وعدّ الـ epochs للـ early stopping.",
     "ده نفس الـ loop اللي اشتغل لحد 40 epoch على الـ 1,790 صورة (src/training/trainer.py)، وبيشرح إزاي أحسن checkpoint "
     "اتختار بالـ validation IoU مش بالـ test.",
     "3 سطور 'epoch N: train loss ... | val IoU ... | lr ...' (وأحسن epoch عليها *)، وأحسن IoU في التجربة وملاحظة. بـ 16 صورة و3 epochs بس الـ IoU بيفضل حوالي 0.05: الـ loop شغال، لكن التعلم الحقيقي محتاج التدريب الكامل 40 epoch.",
     LOOP_CODE)

# 13 --------------------------------------------------------------------------------------------
step("16. The real training curves",
     "Plots validation IoU and training loss per epoch from the saved logs of the three real 40-epoch runs.",
     "Shows the loss comparison (BCE vs BCE+Dice) and the architecture comparison (scratch vs ResNet34) that decided the final model.",
     "Two charts: validation IoU (ResNet34 clearly highest, about 0.50) and training loss going down for each run.",
     "بترسم الـ validation IoU والـ training loss لكل epoch من سجلات التلات تجارب الحقيقية (40 epoch).",
     "بتوضح مقارنة الـ loss (BCE مقابل BCE+Dice) ومقارنة المعماريتين (من الصفر مقابل ResNet34) اللي حددوا الموديل النهائي.",
     "رسمتين: الـ validation IoU (الـ ResNet34 أعلى بوضوح، حوالي 0.50) والـ training loss بينزل في كل تجربة.",
     CODE[12])

step("17. Threshold tuning and model selection (validation only)",
     "Predicts 20 validation images with the final model, measures the mean IoU at every threshold from 0.10 to 0.90 and picks "
     "the best; then prints the official sweep over all 170 validation images for both models and shows its chart.",
     "The threshold turns probabilities into coral / not coral, so it changes every metric. Tuning it on validation (never on "
     "test) is fair, and the same sweep decided the final model.",
     "On 20 images the best threshold is 0.80 (IoU 0.544 vs 0.462 at 0.50), with a note that 20 images are too few; then the official "
     "full-validation result (U-Net 0.25 / 0.354, ResNet34 0.50 / 0.504), which is what was used, then the tuning chart.",
     "بتتوقع 20 صورة validation بالموديل النهائي، وبتقيس متوسط الـ IoU عند كل عتبة من 0.10 لـ 0.90 وبتختار الأحسن، وبعدين بتطبع "
     "نتيجة الـ sweep الرسمية على الـ 170 صورة للموديلين وبتعرض رسمتها.",
     "العتبة هي اللي بتحوّل الاحتمال لمرجان أو لأ، فبتأثر على كل المقاييس. ظبطها على الـ validation (مش الـ test) عادل، ونفس "
     "الـ sweep ده هو اللي حدد الموديل النهائي.",
     "على الـ 20 صورة أحسن عتبة 0.80 (IoU 0.544 مقابل 0.462 عند 0.50) مع ملاحظة إن 20 صورة قليلة؛ وبعدها النتيجة الرسمية على "
     "الـ validation كله (U-Net 0.25 و0.354، ResNet34 0.50 و0.504) وهي اللي اتستخدمت فعلًا، وبعدها رسمة الظبط.",
     THRESHOLD_CODE)

# 14 --------------------------------------------------------------------------------------------
step("18. Results on the test set",
     "Loads the saved test results and prints the metric table for Otsu, the scratch U-Net and ResNet34-U-Net, the selection "
     "reason, the Dice/IoU check and the accuracy trap; then shows the error maps.",
     "These are the official numbers of the project (473 test images from 5 unseen sites, evaluated once after all choices "
     "were made on validation).",
     "A table (final IoU 0.522, Dice 0.636 vs Otsu 0.197 / 0.291), the selection reason, True for the identity check, 0.858 for the "
     "'never coral' accuracy, then a figure of best / median / worst predictions with TP / FP / FN colours.",
     "بتحمّل نتايج الـ test المحفوظة وبتطبع جدول المقاييس للـ Otsu والـ U-Net من الصفر والـ ResNet34، وسبب الاختيار، وفحص Dice/IoU، "
     "ومشكلة الـ accuracy، وبعدها خرايط الأخطاء.",
     "دي الأرقام الرسمية للمشروع: 473 صورة test من 5 أماكن جديدة، اتقاسوا مرة واحدة بعد ما كل الاختيارات اتعملت على الـ validation.",
     "جدول (IoU النهائي 0.522 وDice 0.636 مقابل Otsu 0.197 و0.291)، وسبب الاختيار، وTrue لفحص المعادلة، و0.858 لـ accuracy موديل "
     "«مفيش مرجان»، وبعدها صورة أفضل ووسط وأسوأ توقعات بألوان TP وFP وFN.",
     CODE[13])

step("19. Test-set confusion matrices (TP, FP, FN, TN)",
     "Prints the pooled TP / FP / FN / TN pixel counts (and %) over all 473 test images for Otsu, the standard U-Net and the "
     "ResNet34-U-Net, recomputes IoU, Dice, accuracy, precision and recall from those counts, and draws the three matrices.",
     "The project asks for the confusion matrix on the test set. Every metric is built from these four numbers, and the matrices "
     "show WHY accuracy misleads: TN is by far the largest cell for every method.",
     "A table of counts and % for the 3 methods (final model: TP 11.0%, FP 3.6%, FN 3.2%, TN 82.2%), then pooled metrics (final "
     "IoU 0.617, Dice 0.763), then 3 heat maps.",
     "بتطبع أعداد TP وFP وFN وTN (وكنسبة) على كل بكسلات الـ 473 صورة test للـ Otsu والـ U-Net والـ ResNet34، وبتحسب منها IoU وDice "
     "والـ accuracy والـ precision والـ recall، وبترسم الـ 3 مصفوفات.",
     "المشروع طالب الـ confusion matrix على الـ test. كل المقاييس مبنية من الأربع أرقام دول، والمصفوفات بتوضح ليه الـ accuracy مضللة: "
     "الـ TN هو أكبر خانة بفرق كبير عند كل الطرق.",
     "جدول أعداد ونسب للـ 3 طرق (الموديل النهائي: TP 11.0% وFP 3.6% وFN 3.2% وTN 82.2%)، وبعدها المقاييس المجمّعة (IoU 0.617 وDice "
     "0.763 للنهائي)، وبعدها 3 خرايط ألوان.",
     CONFUSION_CODE)

step("20. Results tables",
     "Shows four tables: (A) every metric with its formula as per-image mean ± std, median and pooled value for the 3 methods; "
     "(B) coverage error; (C) IoU per unseen test site; (D) individual test images with TP/FP/FN/TN, IoU, Dice, the identity "
     "2·IoU/(1+IoU) and the Dice − IoU gap; then the largest gap on the test set.",
     "These are the official result tables of the project in one place, including the per-image IoU and Dice the project asks "
     "for and the check of when IoU and Dice are close or far apart.",
     "Table A (final IoU 0.522 ± 0.275, median 0.557, pooled 0.617), Table B (coverage error 40.9 / 12.5 / 3.4 points), Table C (5 "
     "sites), Table D (5 images, the identity holds), and the largest gap 0.172 at IoU 0.414.",
     "بتعرض 4 جداول: (A) كل مقياس بمعادلته كمتوسط ± انحراف ووسيط وقيمة مجمّعة للـ 3 طرق؛ (B) خطأ التغطية؛ (C) الـ IoU في كل مكان "
     "غوص جديد؛ (D) صور test فردية فيها TP وFP وFN وTN والـ IoU والـ Dice والمعادلة 2·IoU/(1+IoU) والفرق بين Dice وIoU؛ وبعدها "
     "أكبر فرق على الـ test.",
     "دي جداول النتايج الرسمية للمشروع في مكان واحد، وفيها الـ IoU والـ Dice لصور فردية زي ما المشروع طالب، وإمتى الـ IoU والـ Dice "
     "بيقربوا أو يبعدوا.",
     "جدول A (IoU النهائي 0.522 ± 0.275، والوسيط 0.557، والمجمّع 0.617)، وجدول B (خطأ التغطية 40.9 و12.5 و3.4 نقطة)، وجدول C (5 "
     "أماكن)، وجدول D (5 صور والمعادلة صحيحة)، وأكبر فرق 0.172 عند IoU 0.414.",
     TABLES_CODE)

step("21. Standard U-Net vs ResNet34-U-Net: the full comparison",
     "Prints one table comparing the two models on every axis: encoder, normalisation, parameters, size, training time, "
     "validation IoU before and after threshold tuning, test IoU / Dice / precision / recall, coverage error, CPU and GPU time.",
     "Answers 'why ResNet34?' with numbers: better on every quality metric AND faster on CPU, even with 3x the parameters.",
     "A 16-row table (e.g. test IoU 0.302 vs 0.522, CPU time 584 ms vs 369 ms), then the selection rule.",
     "بتطبع جدول واحد بيقارن الموديلين في كل حاجة: الـ Encoder، والتوحيد، والـ parameters، والحجم، ووقت التدريب، والـ validation "
     "IoU قبل وبعد ظبط العتبة، والـ IoU والـ Dice والـ precision والـ recall على الـ test، وخطأ التغطية، ووقت الـ CPU والـ GPU.",
     "بيجاوب على سؤال 'ليه ResNet34؟' بالأرقام: أحسن في كل مقاييس الجودة وكمان أسرع على الـ CPU، رغم إن الـ parameters أكتر 3 مرات.",
     "جدول من 16 سطر (مثلًا IoU على الـ test 0.302 مقابل 0.522، ووقت الـ CPU 584 مقابل 369 ms)، وبعدها قاعدة الاختيار.",
     COMPARE_CODE)

step("22. Both models on the same test image",
     "Loads one test photo with its true mask, runs both trained models at their own tuned thresholds, prints their per-image "
     "IoU, Dice, precision and recall, and draws the ground truth next to both error maps.",
     "A direct visual comparison: you can see where the standard U-Net adds false alarms or misses coral compared with ResNet34.",
     "Two lines (one per model) with threshold, IoU, Dice, precision, recall for this image, then 3 panels: truth, U-Net errors, "
     "ResNet34 errors. Without the local checkpoints, a note that they are missing.",
     "بتحمّل صورة test وحقيقتها، وبتشغّل الموديلين كل واحد بعتبته، وبتطبع الـ IoU والـ Dice والـ precision والـ recall لكل موديل "
     "على الصورة دي، وبترسم الحقيقة جنب خريطتي الأخطاء.",
     "مقارنة بالعين مباشرة: تشوف فين الـ U-Net العادي بيدّي إنذارات كاذبة أو بيفوّت مرجان مقارنة بالـ ResNet34.",
     "سطرين (لكل موديل) فيهم العتبة والـ IoU والـ Dice والـ precision والـ recall للصورة دي، وبعدها 3 صور: الحقيقة، وأخطاء "
     "الـ U-Net، وأخطاء الـ ResNet34. ولو الـ checkpoints مش موجودة هتطلع رسالة بكده.",
     SIDE_CODE)

# 15 --------------------------------------------------------------------------------------------
step("23. Inference with the final model + post-processing",
     "Loads the final checkpoint, predicts the coral probability for the sample photo, thresholds it, measures coverage, regions "
     "and time, and draws the overlay and the mask.",
     "This is exactly what the web app does for every upload: same preprocessing, mask back at the original size, and the "
     "measurements the app shows.",
     "The model name and threshold 0.5, then: inference time in ms, coverage 16.8%, regions 13, largest region about 118,000 px; then the "
     "original / overlay / mask figure.",
     "بتحمّل الموديل النهائي، وبتتوقع احتمال المرجان للصورة، وبتطبّق العتبة، وبتحسب التغطية وعدد المناطق والوقت، وبترسم الـ overlay والـ mask.",
     "ده بالظبط اللي الـ app بيعمله مع كل صورة: نفس التجهيز، والـ mask يرجع لمقاس الصورة الأصلي، ونفس القياسات اللي بتظهر.",
     "اسم الموديل والعتبة 0.5، وبعدها: الوقت بالـ ms، والتغطية 16.8%، و13 منطقة، وأكبر منطقة حوالي 118,000 بكسل، ثم صورة الأصل والـ overlay والـ mask.",
     CODE[14])

md("""
## 24. Deployment
- `streamlit_app.py` is the web app: upload or sample → mask, overlay with opacity slider, legend, coverage %, regions,
  inference time, PNG download. It uses the same `CoralPredictor` and `postprocess` as section 23.
- Live: **https://coralvision-ai.streamlit.app** (CPU, about 0.2 s per image). Code: https://github.com/Mohab-Refaai/CoralVision-AI

<div dir="rtl">الـ app (ملف streamlit_app.py) بيستخدم نفس الكود اللي في قسم 23 بالظبط، ومنشور على Streamlit Cloud ومتاح لأي حد على اللينك،
وبيشتغل على CPU في حوالي 0.2 ثانية للصورة.</div>
""")


def main() -> int:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}})
    client.execute()
    nbf.write(nb, OUT)
    print("executed and saved:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
