"""Build notebooks/CoralVision_AI_Walkthrough.ipynb: an explained, line-by-line commented code walkthrough.

    python scripts/build_notebook.py          # writes the notebook and executes it (outputs saved)
The notebook re-uses the real project code and the real saved results; it trains nothing heavy.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "CoralVision_AI_Walkthrough.ipynb"
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------------------------------------
md("""
# CoralVision AI: code walkthrough

**Underwater coral reef segmentation and coverage analysis with U-Net.**

This notebook walks through the project in the same order as the pipeline: data → labels → exploration → baseline →
U-Net architecture → losses and metrics → training → results → inference and post-processing → deployment.
Each cell starts with a short explanation, and **every line of code is commented**.

<div dir="rtl">

**بالعربي:** النوتبوك ده بيشرح كود المشروع خطوة بخطوة بنفس ترتيب البايبلاين: البيانات، ثم التصنيف الثنائي، ثم الاستكشاف،
ثم الـ baseline، ثم معمارية الـ U-Net، ثم دوال الخطأ والمقاييس، ثم التدريب، ثم النتايج، ثم تشغيل الموديل على صورة والـ post-processing،
وفي الآخر النشر. فوق كل خلية شرح قصير، وكل سطر كود عليه تعليق. النتايج المعروضة هي النتايج الحقيقية المحفوظة من التدريب
(مفيش تدريب تقيل بيتعاد هنا).

</div>

- Live app: https://coralvision-ai.streamlit.app
- Code: https://github.com/Mohab-Refaai/CoralVision-AI
""")

md("""
## 1. Setup
Import the libraries, point Python at the project folder, and choose the device (GPU if available, otherwise CPU).

<div dir="rtl">بنستورد المكتبات، ونعرّف مكان المشروع، ونختار الجهاز: GPU لو موجود وإلا CPU.</div>
""")
code("""
import sys, json, time                      # standard library: paths, JSON files, timing
from pathlib import Path                    # object-oriented file paths

ROOT = Path.cwd().resolve()                 # notebook folder ...
if ROOT.name == "notebooks":                # ... if we are inside /notebooks
    ROOT = ROOT.parent                      # go up one level to the project root
sys.path.insert(0, str(ROOT))               # make "import src..." work from the notebook

import numpy as np                          # arrays and maths
import torch                                # deep learning framework (PyTorch)
import matplotlib.pyplot as plt             # plotting
import cv2                                  # OpenCV: resizing, thresholding, morphology

from src.utils import load_config, seed_everything   # project helpers: read config.yaml, fix random seeds

cfg = load_config(ROOT / "configs" / "config.yaml")  # the single source of all settings
seed_everything(cfg["project"]["seed"])               # seed 42 -> reproducible results
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU when available
print("project root:", ROOT)                          # show where we are
print("device:", device, "| torch", torch.__version__) # show the device and the PyTorch version
""")

# ---------------------------------------------------------------------------------------------
md("""
## 2. The dataset: CoralscapesV2
2,433 Red Sea images (1024×2048) with a class id per pixel (95 classes; 0 = unlabeled). We use the **official** splits.
The numbers below come from our validation script (`scripts/validate_dataset.py`), which checked every file.

<div dir="rtl">الداتا فيها 2,433 صورة من البحر الأحمر، وكل بكسل ليه رقم class من 95 (والصفر معناه من غير تعليم). استخدمنا التقسيم
الرسمي. الأرقام دي جاية من سكريبت التحقق اللي راجع كل ملف.</div>
""")
code("""
val_report = json.loads((ROOT / "reports" / "dataset_validation.json").read_text())  # saved validation results
print("validation status:", val_report["status"])                                   # PASS = every file is well formed
for split, r in val_report["splits"].items():                                       # train / validation / test
    print(f"{split:10s} images={r['rows_in_files']:5d}  sites={len(r['sites']):2d}  "  # number of images and dive sites
          f"unlabeled={r['unlabeled_pixel_share']:.1%}")                              # share of unlabeled pixels
print("site overlap between splits:", val_report["site_overlap"])                    # leakage check (test is site-disjoint)
""")

# ---------------------------------------------------------------------------------------------
md("""
## 3. From 95 classes to a binary mask
Coral = **alive + bleached** coral classes (44 ids) → 1. Every other class → 0. Unlabeled (id 0) → **255 = ignore**,
so it never counts as background in the loss or the metrics. A 256-entry lookup table (LUT) converts a mask in one step.

<div dir="rtl">بنحوّل الـ 95 نوع لتصنيف ثنائي: المرجان الحي والمبيّض = 1، والباقي = 0، والبكسلات من غير تعليم = 255 يعني "تجاهل".
بنستخدم جدول تحويل (LUT) بيحوّل الـ mask كله في خطوة واحدة.</div>
""")
code("""
from src.data.class_mapping import STATE_GROUPS, coral_ids, build_binary_lut   # the project's class mapping

for state, ids in STATE_GROUPS.items():                     # alive / bleached / dead / algae_covered groups
    print(f"{state:14s} {len(ids):2d} classes")             # how many fine classes in each group
coral = coral_ids(cfg["binary_task"]["coral_states"])        # the approved coral set: alive + bleached
print("coral classes used as 1:", len(coral))               # -> 44

lut = build_binary_lut(cfg["binary_task"]["coral_states"])  # 256-entry table: class id -> {0, 1, 255}
toy_mask = np.array([[0, 2, 3, 4], [14, 69, 65, 95]], np.uint8)  # small example of class ids
print(toy_mask)                                              # original ids (0 unlabeled, 2 acropora alive, 4 acropora dead ...)
print(lut[toy_mask])                                         # binary result: 255 = ignore, 1 = coral, 0 = not coral
""")

# ---------------------------------------------------------------------------------------------
md("""
## 4. Data exploration: how imbalanced is the problem?
Coral is about 25% of labelled train pixels and 14% of test pixels (retinal vessels in the section: 8–12%).
So background dominates: a model could look accurate by predicting background. That is why we judge with IoU/Dice.

<div dir="rtl">المرجان حوالي 25% من بكسلات التدريب و14% في الـ test، فالخلفية هي الأغلبية. علشان كده الـ accuracy ممكن تضلل،
وبنعتمد على IoU وDice.</div>
""")
code("""
coral_states = cfg["binary_task"]["coral_states"]                               # ['alive', 'bleached']
for split, r in val_report["splits"].items():                                   # per split
    coral_all = sum(r["coral_pixel_share_by_state"][s] for s in coral_states)   # coral share of ALL pixels
    labelled = 1 - r["unlabeled_pixel_share"]                                   # share of pixels that have a label
    print(f"{split:10s} coral = {coral_all / labelled:.1%} of labelled pixels")  # coral share of LABELLED pixels

img = plt.imread(ROOT / "reports" / "figures" / "explore_pixel_balance.png")    # figure made by scripts/explore_data.py
plt.figure(figsize=(8, 3.2)); plt.imshow(img); plt.axis("off"); plt.show()     # show it
""")

# ---------------------------------------------------------------------------------------------
md("""
## 5. Preprocessing and synchronized augmentation
One code path for training, evaluation and the app: resize (area for shrinking, bilinear to the input size) → normalise.
Masks always use **nearest-neighbour**, so no class id is invented. Augmentation is applied to image **and** mask together.

<div dir="rtl">نفس التجهيز بالظبط في التدريب والتقييم والـ app: تصغير ثم توحيد الألوان (normalize). الـ mask بيتصغّر بطريقة nearest
علشان ما يخترعش أرقام جديدة. والـ augmentation بيتطبّق على الصورة والـ mask مع بعض.</div>
""")
code("""
from PIL import Image                                                      # read the JPG sample
from src.data.preprocessing import preprocess_for_model                   # the exact preprocessing used everywhere
from src.data.dataset import build_train_transform                        # the augmentation pipeline (Albumentations)

sample_path = sorted((ROOT / "data" / "samples").glob("*.jpg"))[1]         # one test-split sample image
rgb = np.asarray(Image.open(sample_path).convert("RGB"))                   # H x W x 3, uint8
print("original image:", rgb.shape)                                       # 1024 x 2048 x 3

cache_hw = cfg["preprocess"]["cache_size"]                                 # [512, 1024]
input_hw = cfg["preprocess"]["input_size"]                                 # [256, 512] = network input
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]                   # ImageNet stats (final model's encoder)
x = preprocess_for_model(rgb, cache_hw, input_hw, mean, std)               # resize + normalise -> 3 x 256 x 512 float
print("network input:", x.shape, "mean≈", x.mean().round(2), "std≈", x.std().round(2))

tf = build_train_transform(cfg)                                            # crop/scale, flips, rotation, colour (train only)
tf.set_random_seed(0)                                                      # reproducible demo
fake_mask = np.zeros(rgb.shape[:2], np.uint8); fake_mask[300:700, 600:1400] = 1   # a rectangle "mask" to see the geometry
small = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)         # cached resolution
small_m = cv2.resize(fake_mask, (1024, 512), interpolation=cv2.INTER_NEAREST)
fig, ax = plt.subplots(2, 3, figsize=(12, 4))                              # 3 random augmentations
for i in range(3):
    out = tf(image=small, mask=small_m)                                    # SAME random transform for image and mask
    ax[0, i].imshow(out["image"]); ax[0, i].axis("off")                    # augmented image
    ax[1, i].imshow(out["mask"], cmap="gray"); ax[1, i].axis("off")        # augmented mask stays aligned
plt.suptitle("synchronized augmentation: image (top) and mask (bottom)"); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md("""
## 6. Classical baseline: Otsu thresholding
No learning: convert to one colour feature, blur, let Otsu pick the threshold that best splits the histogram in two.
The feature (`red_minus_blue`) was chosen on the validation set.
**Limits:** a fixed rule with no context, so coral, algae, sand and rock of similar colour get mixed up.

<div dir="rtl">طريقة كلاسيكية من غير تعلّم: بنحوّل الصورة لقناة لون واحدة، وOtsu بيختار أحسن عتبة تقسم الـ histogram لنصين. عيبها إنها
قاعدة ثابتة من غير سياق، فبتخلط المرجان بالطحالب أو الرمل أو الصخر اللي لونهم قريب.</div>
""")
code("""
from src.baseline.classical import otsu_segment                             # the baseline used in the report

work = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)          # same working size as the U-Net cache
base_mask = otsu_segment(work, "red_minus_blue", invert=False)              # 1 where the feature is above Otsu's threshold
print("baseline predicts coral on", f"{base_mask.mean():.1%}", "of the image")   # usually far too much
baseline = json.loads((ROOT / "reports" / "baseline" / "test_summary.json").read_text())  # real test results
print("baseline on the whole test set: IoU", round(baseline["per_image_mean"]["iou"]["mean"], 3),
      "| precision", round(baseline["per_image_mean"]["precision"]["mean"], 3))           # low precision = many false alarms
plt.figure(figsize=(10, 3)); plt.subplot(1, 2, 1); plt.imshow(work); plt.axis("off")
plt.subplot(1, 2, 2); plt.imshow(base_mask, cmap="gray"); plt.title("Otsu mask"); plt.axis("off"); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md("""
## 7. The U-Net architecture (from scratch)
- **Encoder**: 4 × [two 3×3 conv + BatchNorm + ReLU] then 2×2 max-pool → size ÷2, channels ×2 (32, 64, 128, 256).
- **Bottleneck**: deepest block, 512 channels at 16×32 (most context).
- **Decoder**: 4 × [2×2 transposed conv (size ×2) → concatenate the skip → two 3×3 conv].
- **Skip connections**: give the decoder the fine detail lost by pooling → sharp boundaries.
- **Padding 'same' (P=1)**: sizes match, so no cropping before concatenation.
- **Output**: 1 channel of logits; sigmoid only at inference (binary task).

<div dir="rtl">الـ Encoder بيصغّر ويفهم، والـ Bottleneck أعمق نقطة، والـ Decoder بيكبّر ويرجّع الـ mask، والـ Skip connections بتنقل
التفاصيل علشان الحواف تبقى حادة. ده نفس الكود اللي في <code>src/models/unet.py</code>، مكتوب هنا بتعليقات.</div>
""")
code("""
from torch import nn                                                        # neural-network building blocks

class DoubleConv(nn.Sequential):
    \"\"\"(3x3 conv -> BatchNorm -> ReLU) x 2. padding=1 keeps height and width.\"\"\"
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),  # 3x3 conv, 'same' padding; no bias (BN adds the shift)
            nn.BatchNorm2d(out_ch),                              # normalises activations -> stable training at lr 1e-3
            nn.ReLU(inplace=True),                               # non-linearity
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), # second 3x3 conv: larger receptive field
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

class Up(nn.Module):
    \"\"\"Decoder step: learned x2 upsampling, concatenate the skip, DoubleConv.\"\"\"
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)  # transposed conv: doubles H and W
        self.conv = DoubleConv(out_ch * 2, out_ch)                            # *2 because the skip is concatenated
    def forward(self, x, skip):
        x = self.up(x)                                  # upsample the deeper feature map
        x = torch.cat([skip, x], dim=1)                 # skip connection: stack encoder detail on the channels axis
        return self.conv(x)                             # fuse detail (skip) and context (deep features)

class UNet(nn.Module):
    \"\"\"U-Net returning 1 logit per pixel.\"\"\"
    def __init__(self, in_channels=3, base_filters=32, depth=4):
        super().__init__()
        widths = [base_filters * 2 ** i for i in range(depth + 1)]      # [32, 64, 128, 256, 512]
        self.encoders = nn.ModuleList()                                  # the contracting path
        ch = in_channels                                                 # starts with 3 (RGB)
        for w in widths[:-1]:                                            # 32, 64, 128, 256
            self.encoders.append(DoubleConv(ch, w)); ch = w              # each stage doubles the channels
        self.pool = nn.MaxPool2d(2)                                      # 2x2 max pooling: halves H and W, no parameters
        self.bottleneck = DoubleConv(widths[-2], widths[-1])             # 256 -> 512 channels at the lowest resolution
        self.decoders = nn.ModuleList(Up(widths[i + 1], widths[i]) for i in reversed(range(depth)))  # 512->256->...->32
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)               # 1x1 conv: 32 channels -> 1 logit per pixel
    def forward(self, x):
        skips = []                                       # encoder outputs saved for the skip connections
        for enc in self.encoders:
            x = enc(x); skips.append(x)                  # features at this resolution -> keep a copy
            x = self.pool(x)                             # then go one level down
        x = self.bottleneck(x)                           # deepest representation
        for dec, skip in zip(self.decoders, reversed(skips)):  # walk back up, pairing with the same-size skip
            x = dec(x, skip)
        return self.head(x)                              # raw logits (sigmoid is applied only at inference)

model = UNet()                                                           # default: base 32 filters, depth 4
n_params = sum(p.numel() for p in model.parameters())                    # count trainable parameters
from src.models.unet import UNet as ProjectUNet                          # the class used in training
assert n_params == sum(p.numel() for p in ProjectUNet().parameters())    # identical to the project's model
print(f"parameters: {n_params:,}")                                       # 7,763,041
""")

md("""
### Checking every output shape
Formula from the section: **Output = ⌊(N − K + 2P) / S⌋ + 1**.
3×3 conv, P=1, S=1: (256 − 3 + 2)/1 + 1 = 256 (size kept). Max-pool K=2, S=2: (256 − 2)/2 + 1 = 128 (halved).
Transposed conv: (N − 1)·S − 2P + K = (16 − 1)·2 + 2 = 32 (doubled). Four poolings → input must be a multiple of 16.

<div dir="rtl">بنتأكد من مقاس كل طبقة بالكود (forward hooks) وبالمعادلة: الـ conv بيحافظ على المقاس، والـ pooling بيقسمه على 2،
والـ transposed conv بيضاعفه.</div>
""")
code("""
def conv_out(N, K, P, S):                       # the formula from the section
    return (N - K + 2 * P) // S + 1             # floor division = the ⌊ ⌋ in the formula
print("conv 3x3:", conv_out(256, 3, 1, 1), "| maxpool:", conv_out(256, 2, 0, 2),
      "| transposed conv:", (16 - 1) * 2 - 2 * 0 + 2)

shapes = []                                                     # (layer name, output shape)
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.append((n, tuple(o.shape))))
         for n, m in [(f"encoder{i+1}", e) for i, e in enumerate(model.encoders)]
                     + [("bottleneck", model.bottleneck)]
                     + [(f"decoder{i+1}", d) for i, d in enumerate(model.decoders)]
                     + [("head", model.head)]]                  # a hook records each block's output
with torch.no_grad():                                           # no gradients needed for a shape check
    y = model(torch.zeros(1, 3, 256, 512))                      # one fake image at the training input size
for h in hooks: h.remove()                                      # clean up the hooks
for name, s in shapes:
    print(f"{name:11s} -> {s}")                                 # e.g. encoder1 -> (1, 32, 256, 512)
assert y.shape == (1, 1, 256, 512)                              # output mask has the input size
""")

# ---------------------------------------------------------------------------------------------
md("""
## 8. The final model: U-Net with a pre-trained ResNet34 encoder
Same decoder idea, but the encoder is ResNet34 trained on ImageNet: it already knows edges, colours and textures,
so it needs fewer coral images to learn. It downsamples 5 times (to H/32), so the decoder has 5 up-steps.

<div dir="rtl">الموديل النهائي: نفس فكرة الـ Decoder، بس الـ Encoder هو ResNet34 متدرّب قبل كده على ImageNet، فهو عارف الحواف والألوان
والملمس، وبيحتاج صور مرجان أقل علشان يتعلم. بيصغّر 5 مرات، فالـ Decoder فيه 5 مراحل.</div>
""")
code("""
from src.models.resnet_unet import ResNet34UNet               # the project's ResNet34-U-Net

r_model = ResNet34UNet(pretrained=False)                      # architecture only (the trained weights come from the checkpoint)
print(f"ResNet34-U-Net parameters: {sum(p.numel() for p in r_model.parameters()):,}")  # 24,349,441
with torch.no_grad():
    s0 = r_model.stem(torch.zeros(1, 3, 256, 512))            # stem: 7x7 conv stride 2 -> H/2
    s1 = r_model.layer1(r_model.pool(s0))                     # maxpool + layer1 -> H/4
    s2 = r_model.layer2(s1); s3 = r_model.layer3(s2)          # H/8, H/16
    b = r_model.layer4(s3)                                    # bottleneck at H/32
for n, t in [("stem", s0), ("layer1", s1), ("layer2", s2), ("layer3", s3), ("layer4 (bottleneck)", b)]:
    print(f"{n:20s} {tuple(t.shape)}")                        # skips used by the decoder: stem, layer1, layer2, layer3
""")

# ---------------------------------------------------------------------------------------------
md("""
## 9. Losses: BCE, Dice and Jaccard
- **BCE** scores every pixel separately → dominated by the many background pixels.
- **Dice loss = 1 − Dice** and **Jaccard loss = 1 − IoU** score the *overlap*, so they ignore the class ratio.
- Because Dice ≥ IoU, the Jaccard loss is always ≥ the Dice loss: it penalises errors more strongly.
Unlabeled pixels (255) are removed from every loss.

<div dir="rtl">الـ BCE بتحاسب كل بكسل لوحده، فبتتأثر بالخلفية الكتير. الـ Dice loss والـ Jaccard loss بيقيسوا التداخل، فمش بيتأثروا
بالنسبة، والـ Jaccard أشد في العقاب. والبكسلات اللي من غير تعليم بتتشال من الحساب.</div>
""")
code("""
from src.training.losses import MaskedBCEWithLogits, SoftDiceLoss, BCEDiceLoss   # losses used in training

target = torch.tensor([[[1, 1, 0, 0], [0, 0, 0, 255]]])          # 1 = coral, 0 = background, 255 = ignore
logits = torch.tensor([[[[3.0, -1.0, 0.5, -3.0], [-2.0, -2.0, -2.0, 9.0]]]])  # model outputs (before sigmoid)
bce, dice, both = MaskedBCEWithLogits()(logits, target), SoftDiceLoss()(logits, target), BCEDiceLoss()(logits, target)
print(f"BCE {bce:.3f} | Dice loss {dice:.3f} | BCE+Dice {both:.3f}")   # BCE+Dice = BCE + 1.0 * Dice loss

p = (torch.sigmoid(logits[0, 0]) >= 0.5).int()                   # hard prediction at threshold 0.5
valid = target[0] != 255                                         # ignore mask
tp = ((p == 1) & (target[0] == 1) & valid).sum().item()          # true positives
fp = ((p == 1) & (target[0] == 0) & valid).sum().item()          # false positives
fn = ((p == 0) & (target[0] == 1) & valid).sum().item()          # false negatives
iou, dsc = tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)      # IoU (Jaccard) and Dice
print(f"IoU {iou:.3f} -> Jaccard loss {1 - iou:.3f} | Dice {dsc:.3f} -> Dice loss {1 - dsc:.3f}")  # Jaccard loss is larger
""")

# ---------------------------------------------------------------------------------------------
md("""
## 10. Metrics: confusion matrix, IoU, Dice
Per image: TP, FP, FN, TN (ignored pixels removed) → accuracy, precision, recall, specificity, IoU, Dice.
We check **Dice = 2·IoU / (1 + IoU)** and **Dice ≥ IoU** — they hold for every image.

<div dir="rtl">لكل صورة بنحسب TP وFP وFN وTN، وبعدين كل المقاييس. وبنتأكد إن Dice = 2·IoU/(1+IoU) وإن Dice ≥ IoU في كل صورة.</div>
""")
code("""
from src.evaluation.metrics import confusion, metrics_from_confusion, check_dice_iou_identity  # project metric code

pred = np.array([[1, 1, 0, 0], [1, 0, 0, 1]])                    # a toy prediction
gt = np.array([[1, 0, 0, 255], [1, 1, 0, 255]])                  # toy ground truth (255 = ignored)
c = confusion(pred, gt)                                          # counts TP/FP/FN/TN on labelled pixels only
mtr = metrics_from_confusion(c)                                  # accuracy, precision, recall, specificity, iou, dice
print(c)                                                         # Confusion(tp=2, fp=1, fn=1, tn=2)
print({k: round(v, 3) for k, v in mtr.items()})
print("identity holds:", check_dice_iou_identity(mtr), "| 2*IoU/(1+IoU) =", round(2 * mtr['iou'] / (1 + mtr['iou']), 3))
""")

# ---------------------------------------------------------------------------------------------
md("""
## 11. Training
Adam (lr 1e-3), ReduceLROnPlateau, early stopping, batch 8, bf16 on the GPU, best checkpoint by validation IoU.
Below: **one real training step** explained line by line on 4 cached training images (if the cache is present),
then the **real saved training curves** of the full 40-epoch runs.

<div dir="rtl">بنوضح خطوة تدريب واحدة حقيقية سطر بسطر، وبعدها بنعرض منحنيات التدريب الحقيقية المحفوظة من الـ 40 epoch.</div>
""")
code("""
from src.data.dataset import CoralDataset                              # reads the cached train images + masks
from src.training.losses import build_loss                             # 'bce' or 'bce_dice'

proc = ROOT / cfg["preprocess"]["processed_root"]                      # data/processed (built by prepare_data.py)
if (proc / "index.csv").exists():                                      # the cache is local (6 GB, not on GitHub)
    ds = CoralDataset(cfg, "train", proc, train=True, limit=4)         # 4 augmented training samples
    xb = torch.stack([ds[i][0] for i in range(4)]).to(device)          # images: 4 x 3 x 256 x 512
    yb = torch.stack([ds[i][1] for i in range(4)]).to(device)          # masks:  4 x 256 x 512 with {0, 1, 255}
    net = UNet().to(device)                                            # fresh model (random weights)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["train"]["lr"])    # Adam optimiser, learning rate 1e-3
    loss_fn = build_loss("bce_dice")                                   # the loss that won on validation
    for step in range(3):                                              # 3 steps just to show the mechanics
        opt.zero_grad(set_to_none=True)                                # 1) clear old gradients
        logits = net(xb)                                               # 2) forward pass -> logits
        loss = loss_fn(logits, yb)                                     # 3) loss on labelled pixels only
        loss.backward()                                                # 4) back-propagation: compute gradients
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)          # 5) clip gradients for stability
        opt.step()                                                     # 6) update the weights
        print(f"step {step}: loss {loss.item():.4f}")                  # the loss goes down
else:
    print("data cache not found: run scripts/prepare_data.py to rebuild it (the saved curves below are still real)")
""")
code("""
hist = {run: json.loads((ROOT / "checkpoints" / run / "history.json").read_text())   # per-epoch logs
        for run in ("bce", "bce_dice", "resnet34_unet")
        if (ROOT / "checkpoints" / run / "history.json").exists()}
if hist:                                                                     # training logs are local (not on GitHub)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    for run, h in hist.items():
        ep = [r["epoch"] for r in h]                                         # x axis: epoch
        ax[0].plot(ep, [r["val_iou"] for r in h], label=run)                 # validation IoU per epoch
        ax[1].plot(ep, [r["train_loss"] for r in h], label=run)              # training loss per epoch
    ax[0].set_title("validation IoU"); ax[1].set_title("training loss"); ax[0].legend(); plt.show()
else:                                                                        # fall back to the saved figure
    plt.figure(figsize=(11, 7)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "training_curves_architectures.png"))
    plt.axis("off"); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md("""
## 12. Results on the test set (473 images, 5 unseen sites, evaluated once)
All choices (loss, architecture, threshold) were made on **validation**; the test set was used once at the end.

<div dir="rtl">كل الاختيارات اتعملت على الـ validation، والـ test اتقاس مرة واحدة في الآخر.</div>
""")
code("""
res = json.loads((ROOT / "reports" / "test_results.json").read_text())            # saved by scripts/evaluate.py
names = {"unet": "U-Net (scratch)", "resnet34_unet": "ResNet34-U-Net (final)"}
print(f"{'metric':12s} {'Otsu':>7s} {'U-Net':>7s} {'ResNet34':>9s}")
for k in ("iou", "dice", "precision", "recall", "specificity", "accuracy"):      # per-image means
    print(f"{k:12s} {res['baseline']['per_image'][k]['mean']:7.3f} "
          f"{res['test_per_image']['unet'][k]['mean']:7.3f} {res['test_per_image']['resnet34_unet'][k]['mean']:9.3f}")
print("final model:", res["final_model"], "-", res["selection_reason"])         # chosen on validation
print("Dice = 2IoU/(1+IoU) and Dice >= IoU on every test image:", res["dice_iou_identity_holds_every_image"])
print(f"accuracy of a model that NEVER predicts coral: {res['all_background_accuracy']['per_image_mean']:.3f}"
      "  -> accuracy is misleading; IoU is our main metric")
plt.figure(figsize=(14, 5)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "qualitative_predictions.png"))
plt.axis("off"); plt.title("error maps: aqua = TP, orange = FP, violet = FN"); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md("""
## 13. Inference with the final model + post-processing (exactly what the app does)
original image → same preprocessing as training → U-Net → sigmoid → resize back to the original size → threshold →
(optional open/close) → connected components → coral pixels, coverage %, number of regions, largest region, time.

<div dir="rtl">ده نفس اللي الـ app بيعمله بالظبط: نفس التجهيز، ثم الموديل، ثم نرجّع الـ mask لمقاس الصورة الأصلي، ثم العتبة، ثم نعدّ
المناطق، ونحسب النسبة والوقت.</div>
""")
code("""
from src.inference.predictor import CoralPredictor                     # loads the checkpoint + its preprocessing settings
from src.postprocessing.postprocess import postprocess                 # threshold, morphology, connected components

predictor = CoralPredictor(ROOT / "checkpoints" / "best_model.pt")    # final model (weights + norm stats + tuned threshold)
print("model:", predictor.selection.get("arch"), "| tuned threshold:", predictor.selection.get("threshold"))
t0 = time.perf_counter()                                               # start the clock
prob = predictor.predict_proba(rgb)                                    # probability map at the ORIGINAL size (1024 x 2048)
ms = (time.perf_counter() - t0) * 1000                                 # inference time in milliseconds
mask, stats = postprocess(prob, threshold=predictor.selection.get("threshold", 0.5))  # binary mask + measurements
print(f"inference {ms:.0f} ms on {predictor.device} | coverage {stats.coverage_pct:.1f}% | "
      f"regions {stats.n_regions} | largest region {stats.largest_region_px:,} px")   # pixels only, no physical units

overlay = rgb.astype(np.float32).copy()                                # draw the coral in pink over the photo
overlay[mask == 1] = overlay[mask == 1] * 0.5 + np.array([255, 92, 141]) * 0.5
fig, ax = plt.subplots(1, 3, figsize=(15, 3))
ax[0].imshow(rgb); ax[0].set_title("original")                         # input photo
ax[1].imshow(overlay.astype(np.uint8)); ax[1].set_title("coral overlay")  # what the app shows
ax[2].imshow(mask, cmap="gray"); ax[2].set_title("binary mask")        # downloadable mask
for a in ax: a.axis("off")
plt.show()
""")

md("""
## 14. Deployment
- `streamlit_app.py`: the web app (upload or sample → mask, overlay with opacity slider, legend, coverage %, regions, time, PNG download).
- Live: **https://coralvision-ai.streamlit.app** (CPU, about 0.2 s per image). Code: https://github.com/Mohab-Refaai/CoralVision-AI

<div dir="rtl">الـ app منشور على Streamlit Cloud ومتاح لأي حد على اللينك، وبيشتغل على CPU في حوالي 0.2 ثانية للصورة.</div>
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
