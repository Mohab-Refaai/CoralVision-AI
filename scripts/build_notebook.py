"""Build notebooks/CoralVision_AI_Walkthrough.ipynb: an explained, line-by-line commented code walkthrough.

Every code cell is preceded by a card (English + Arabic) saying what the cell does, why it matters and which output to
expect; every code line carries a comment "what it does -> why it matters".

    python scripts/build_notebook.py          # writes the notebook and executes it (outputs saved)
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
prints*. Inside the code, every line ends with a comment in the form `what it does -> why it matters`.

<div dir="rtl">

**إزاي تقرأ النوتبوك:** قبل كل خلية كود فيه جدول صغير بيقول الخلية بتعمل إيه، وليه مهمة، وهتطلّع إيه. وجوه الكود كل سطر عليه تعليق
بالشكل ده: <code>بيعمل إيه -> ليه مهم</code>. النتايج المعروضة هي النتايج الحقيقية المحفوظة من التدريب، ومفيش تدريب تقيل بيتعاد هنا.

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
     """
import sys, json, time                     # standard library -> paths, reading JSON results, timing inference
from pathlib import Path                   # file paths as objects -> works the same on Windows and Linux

ROOT = Path.cwd().resolve()                # folder the notebook runs in -> starting point to find the project
if ROOT.name == "notebooks":               # are we inside /notebooks? -> the project root is one level up
    ROOT = ROOT.parent                     # go up one level -> ROOT now points at the project root
sys.path.insert(0, str(ROOT))              # add the project to Python's search path -> "import src..." works

import numpy as np                         # arrays and maths -> masks and images are numpy arrays
import torch                               # PyTorch -> builds and runs the neural networks
import matplotlib.pyplot as plt            # plotting -> shows images, masks and curves
import cv2                                 # OpenCV -> resizing, thresholding, morphology

from src.utils import load_config, seed_everything   # project helpers -> one config file + reproducibility

cfg = load_config(ROOT / "configs" / "config.yaml")  # read every setting from one file -> no hidden magic numbers
seed_everything(cfg["project"]["seed"])               # fix all random generators to 42 -> same results every run
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # use the GPU if present -> much faster
print("project root:", ROOT)                          # show the project folder -> confirms paths are right
print("device:", device, "| torch", torch.__version__) # show device and PyTorch version -> documents the environment
""")

# 2 ---------------------------------------------------------------------------------------------
step("2. The dataset: CoralscapesV2",
     "Reads the saved report of our dataset-validation script and prints the size of each official split.",
     "Proves the data is complete and correct, and shows the test sites never appear in training (no leakage).",
     "PASS, then images / dive sites / unlabeled % for train, validation and test, then the site overlap check.",
     "بتقرا تقرير سكريبت التحقق من الداتا وبتطبع حجم كل تقسيم رسمي.",
     "بتثبت إن الداتا كاملة وسليمة، وإن أماكن الـ test مش موجودة في التدريب (مفيش تسريب).",
     "كلمة PASS، وبعدها عدد الصور والأماكن ونسبة البكسلات من غير تعليم لكل تقسيم، ثم فحص تداخل الأماكن.",
     """
val_report = json.loads((ROOT / "reports" / "dataset_validation.json").read_text())  # load saved checks -> no need to re-read 6 GB
print("validation status:", val_report["status"])                                   # PASS -> every file decoded and paired correctly
for split, r in val_report["splits"].items():                                       # loop over train / validation / test -> one line each
    print(f"{split:10s} images={r['rows_in_files']:5d}  sites={len(r['sites']):2d}  "  # images and dive sites -> official split sizes
          f"unlabeled={r['unlabeled_pixel_share']:.1%}")                              # unlabeled share -> these pixels will be ignored
print("site overlap between splits:", val_report["site_overlap"])                    # shared sites -> test must share none (clean test)
""")

# 3 ---------------------------------------------------------------------------------------------
step("3. From 95 classes to a binary mask",
     "Shows how the 95 fine classes become coral = 1, not coral = 0, unlabeled = 255 (ignore), with a lookup table.",
     "This defines exactly what the model learns and what the app measures; ignoring unlabeled pixels avoids wrong labels.",
     "Class counts per group (alive 25, bleached 19, dead 20, algae-covered 7), 44 coral classes, then a small mask before and after.",
     "بتوضح إزاي الـ 95 نوع بيبقوا مرجان = 1، ومش مرجان = 0، ومن غير تعليم = 255 (تجاهل)، باستخدام جدول تحويل.",
     "دي بتحدد بالظبط الموديل بيتعلم إيه والـ app بيقيس إيه، وتجاهل البكسلات من غير تعليم بيمنع labels غلط.",
     "عدد الأنواع في كل مجموعة، وإن المرجان 44 نوع، وبعدين mask صغير قبل التحويل وبعده.",
     """
from src.data.class_mapping import STATE_GROUPS, coral_ids, build_binary_lut   # the project's mapping -> same code as training

for state, ids in STATE_GROUPS.items():                     # each coral state group -> shows how the 95 classes were split
    print(f"{state:14s} {len(ids):2d} classes")             # group size -> alive/bleached/dead/algae-covered coral
coral = coral_ids(cfg["binary_task"]["coral_states"])        # union of the approved states (alive + bleached) -> the target class
print("coral classes used as 1:", len(coral))               # 44 -> number of fine classes that become "coral"

lut = build_binary_lut(cfg["binary_task"]["coral_states"])  # 256-entry table id -> {0,1,255} -> converts a whole mask in one step
toy_mask = np.array([[0, 2, 3, 4], [14, 69, 65, 95]], np.uint8)  # example ids: 0 unlabeled, 2 acropora alive, 4 acropora dead...
print(toy_mask)                                              # before -> original fine class ids
print(lut[toy_mask])                                         # after -> 255 ignore, 1 coral (alive/bleached), 0 everything else
""")

# 4 ---------------------------------------------------------------------------------------------
step("4. Data exploration: class balance",
     "Computes the coral share of labelled pixels in each split and shows the pixel-balance figure.",
     "Coral is the minority class, so accuracy would look good even for a bad model: this is why we use IoU/Dice and a Dice loss.",
     "Coral ≈ 24.7% (train), 13.7% (validation), 14.2% (test) of labelled pixels, then a bar chart of coral / background / unlabeled.",
     "بتحسب نسبة المرجان من البكسلات المتعلّم عليها في كل تقسيم، وبتعرض رسمة التوازن.",
     "المرجان أقلية، فالـ accuracy هتطلع عالية حتى لو الموديل وحش، وعلشان كده بنستخدم IoU وDice وDice loss.",
     "المرجان حوالي 24.7% في التدريب و13.7% في الـ validation و14.2% في الـ test، وبعدها رسمة أعمدة للمرجان والخلفية وغير المعلّم.",
     """
coral_states = cfg["binary_task"]["coral_states"]                               # ['alive', 'bleached'] -> what counts as coral
for split, r in val_report["splits"].items():                                   # each split -> compare their balance
    coral_all = sum(r["coral_pixel_share_by_state"][s] for s in coral_states)   # coral share of ALL pixels -> raw amount of coral
    labelled = 1 - r["unlabeled_pixel_share"]                                   # share of labelled pixels -> unlabeled ones are ignored
    print(f"{split:10s} coral = {coral_all / labelled:.1%} of labelled pixels")  # coral / labelled -> the real class balance

img = plt.imread(ROOT / "reports" / "figures" / "explore_pixel_balance.png")    # figure from scripts/explore_data.py -> real statistics
plt.figure(figsize=(8, 3.2)); plt.imshow(img); plt.axis("off"); plt.show()     # display it -> visual proof of the imbalance
""")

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
     """
from PIL import Image                                                       # image reader -> opens the JPG sample
from src.data.preprocessing import preprocess_for_model                    # the one preprocessing function -> used by training AND the app
from src.data.dataset import build_train_transform                         # augmentation pipeline -> train-time only

sample_path = sorted((ROOT / "data" / "samples").glob("*.jpg"))[1]          # one test-split sample -> real underwater photo
rgb = np.asarray(Image.open(sample_path).convert("RGB"))                    # load as H x W x 3 uint8 -> the format the model expects
print("original image:", rgb.shape)                                        # (1024, 2048, 3) -> full-resolution input

cache_hw = cfg["preprocess"]["cache_size"]                                  # [512, 1024] -> first, anti-aliased downscale
input_hw = cfg["preprocess"]["input_size"]                                  # [256, 512] -> network input, keeps the 2:1 shape
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]                    # ImageNet statistics -> what the pre-trained encoder expects
x = preprocess_for_model(rgb, cache_hw, input_hw, mean, std)                # resize + normalise -> 3 x 256 x 512 float tensor-ready array
print("network input:", x.shape, "mean≈", x.mean().round(2), "std≈", x.std().round(2))  # ~0 / ~1 -> normalised values train stably

tf = build_train_transform(cfg)                                             # crop/scale, flips, rotation, colour -> more varied training data
tf.set_random_seed(0)                                                       # fixed seed -> this demo looks the same every run
fake_mask = np.zeros(rgb.shape[:2], np.uint8); fake_mask[300:700, 600:1400] = 1   # a rectangle as a mask -> easy to see the geometry
small = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)          # image at cache size -> same as training input
small_m = cv2.resize(fake_mask, (1024, 512), interpolation=cv2.INTER_NEAREST)  # mask with nearest -> never invents new label values
fig, ax = plt.subplots(2, 3, figsize=(12, 4))                               # 2 rows x 3 columns -> images on top, masks below
for i in range(3):                                                          # three random draws -> different augmentations
    out = tf(image=small, mask=small_m)                                     # ONE call for both -> identical geometry for image and mask
    ax[0, i].imshow(out["image"]); ax[0, i].axis("off")                     # augmented photo -> flipped / rotated / recoloured
    ax[1, i].imshow(out["mask"], cmap="gray"); ax[1, i].axis("off")         # its mask -> moved exactly like the photo
plt.suptitle("synchronized augmentation: image (top) and mask (bottom)"); plt.show()   # display -> proof that labels stay aligned
""")

# 6 ---------------------------------------------------------------------------------------------
step("6. Classical baseline: Otsu thresholding",
     "Runs the non-learning baseline (one colour feature + Otsu threshold) on the sample and prints its real test-set score.",
     "A baseline shows how much deep learning really adds; its weakness (no context) explains why we need a U-Net.",
     "The share of the image Otsu calls coral (far too much), the baseline test IoU 0.197 and precision 0.214, then the photo next to the Otsu mask.",
     "بتشغّل الـ baseline اللي من غير تعلّم (قناة لون + عتبة Otsu) على الصورة، وبتطبع نتيجته الحقيقية على الـ test.",
     "الـ baseline بيوضح الـ deep learning زوّد قد إيه، وعيبه (مفيش سياق) بيشرح ليه محتاجين U-Net.",
     "نسبة الصورة اللي Otsu اعتبرها مرجان (كتير جدًا)، وIoU الـ test 0.197 وprecision 0.214، وبعدها الصورة جنب الـ mask بتاعه.",
     """
from src.baseline.classical import otsu_segment                              # baseline used in the report -> same code, same results

work = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)           # same working size as the U-Net cache -> fair comparison
base_mask = otsu_segment(work, "red_minus_blue", invert=False)               # feature chosen on validation -> 1 above Otsu's threshold
print("baseline predicts coral on", f"{base_mask.mean():.1%}", "of the image")   # predicted coverage -> usually far too high
baseline = json.loads((ROOT / "reports" / "baseline" / "test_summary.json").read_text())  # saved test results -> real numbers
print("baseline on the whole test set: IoU", round(baseline["per_image_mean"]["iou"]["mean"], 3),        # IoU -> overlap with truth
      "| precision", round(baseline["per_image_mean"]["precision"]["mean"], 3))                           # precision -> many false alarms
plt.figure(figsize=(10, 3)); plt.subplot(1, 2, 1); plt.imshow(work); plt.axis("off")                      # left: the photo
plt.subplot(1, 2, 2); plt.imshow(base_mask, cmap="gray"); plt.title("Otsu mask"); plt.axis("off"); plt.show()  # right: Otsu's guess
""")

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
     """
from torch import nn                                                        # PyTorch layers -> Conv2d, BatchNorm2d, ReLU, ...

class DoubleConv(nn.Sequential):                                          # basic U-Net block -> used in encoder, bottleneck and decoder
    \"\"\"(3x3 conv -> BatchNorm -> ReLU) x 2; padding=1 keeps height and width.\"\"\"
    def __init__(self, in_ch, out_ch):                                    # in/out channel counts -> sizes differ per level
        super().__init__(                                                  # Sequential runs these layers in order -> conv, BN, ReLU, conv, BN, ReLU
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),  # 3x3 conv with 'same' padding -> learns local patterns, size unchanged
            nn.BatchNorm2d(out_ch),                              # normalise activations -> stable, faster training at lr 1e-3
            nn.ReLU(inplace=True),                               # non-linearity -> lets the network learn complex shapes
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), # second 3x3 conv -> larger receptive field (sees 5x5 area)
            nn.BatchNorm2d(out_ch),                              # normalise again -> same reason as above
            nn.ReLU(inplace=True),                               # non-linearity -> same reason as above
        )

class Up(nn.Module):                                                      # one decoder stage -> goes up one level of the U
    \"\"\"Decoder step: learned x2 upsampling, concatenate the skip, DoubleConv.\"\"\"
    def __init__(self, in_ch, out_ch):                                    # in_ch from below, out_ch = skip channels -> halves the channels
        super().__init__()                                                    # initialise nn.Module -> registers the layers below
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)  # transposed conv -> doubles H and W with learned weights
        self.conv = DoubleConv(out_ch * 2, out_ch)                            # *2 channels -> because the skip is concatenated
    def forward(self, x, skip):                                           # x = deeper features, skip = encoder copy -> the two inputs of a decoder step
        x = self.up(x)                                  # upsample deep features -> back to the skip's resolution
        x = torch.cat([skip, x], dim=1)                 # skip connection: stack channels -> adds the fine detail lost by pooling
        return self.conv(x)                             # fuse detail + context -> refined features at this resolution

class UNet(nn.Module):                                                    # the full network -> encoder + bottleneck + decoder + head
    \"\"\"U-Net returning 1 logit per pixel.\"\"\"
    def __init__(self, in_channels=3, base_filters=32, depth=4):          # RGB input, 32 filters, 4 levels -> the configured defaults
        super().__init__()                                               # initialise nn.Module -> required by PyTorch
        widths = [base_filters * 2 ** i for i in range(depth + 1)]      # [32, 64, 128, 256, 512] -> channels double at each level
        self.encoders = nn.ModuleList()                                  # list of encoder stages -> the contracting path
        ch = in_channels                                                 # start with 3 channels -> an RGB image
        for w in widths[:-1]:                                            # 32, 64, 128, 256 -> four encoder stages
            self.encoders.append(DoubleConv(ch, w)); ch = w              # add a stage -> each one doubles the channels
        self.pool = nn.MaxPool2d(2)                                      # 2x2 max pooling -> halves H and W, no parameters
        self.bottleneck = DoubleConv(widths[-2], widths[-1])             # 256 -> 512 at 16x32 -> the most global context
        self.decoders = nn.ModuleList(Up(widths[i + 1], widths[i]) for i in reversed(range(depth)))  # 512->256->128->64->32 -> expanding path
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)               # 1x1 conv: 32 -> 1 channel -> one coral logit per pixel
    def forward(self, x):                                                 # x = batch of images -> returns logits of the same height/width
        skips = []                                       # store encoder outputs -> needed later by the skip connections
        for enc in self.encoders:                        # go down the encoder -> 4 stages
            x = enc(x); skips.append(x)                  # extract features and keep a copy -> detail for the decoder
            x = self.pool(x)                             # downsample -> next stage sees a larger area
        x = self.bottleneck(x)                           # deepest block -> summarises the whole scene
        for dec, skip in zip(self.decoders, reversed(skips)):  # go up, pairing each level with the same-size skip -> U shape
            x = dec(x, skip)                             # upsample + concat + conv -> recovers precise locations
        return self.head(x)                              # raw logits -> sigmoid is applied only at inference

model = UNet()                                                           # build the default model -> base 32 filters, depth 4
n_params = sum(p.numel() for p in model.parameters())                    # count all weights -> model size
from src.models.unet import UNet as ProjectUNet                          # the class that was actually trained -> compare against it
assert n_params == sum(p.numel() for p in ProjectUNet().parameters())    # must be identical -> this notebook shows the real model
print(f"parameters: {n_params:,}")                                       # 7,763,041 -> the scratch U-Net's size
""")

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
     """
def conv_out(N, K, P, S):                       # the formula from the section -> output size of a conv / pool layer
    return (N - K + 2 * P) // S + 1             # // is floor division -> the ⌊ ⌋ in the formula
print("conv 3x3:", conv_out(256, 3, 1, 1),      # K=3, P=1, S=1 -> 256: size kept ('same' padding)
      "| maxpool:", conv_out(256, 2, 0, 2),     # K=2, P=0, S=2 -> 128: size halved
      "| transposed conv:", (16 - 1) * 2 - 2 * 0 + 2)   # (N-1)*S - 2P + K -> 32: size doubled

shapes = []                                                     # collected (name, shape) pairs -> the layer table
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.append((n, tuple(o.shape))))   # hook = callback after a block runs -> records its output shape
         for n, m in [(f"encoder{i+1}", e) for i, e in enumerate(model.encoders)]            # the 4 encoder stages
                     + [("bottleneck", model.bottleneck)]                                    # the bottleneck
                     + [(f"decoder{i+1}", d) for i, d in enumerate(model.decoders)]          # the 4 decoder stages
                     + [("head", model.head)]]                                               # the output layer
with torch.no_grad():                                           # no gradients -> faster, we only need shapes
    y = model(torch.zeros(1, 3, 256, 512))                      # one dummy image at the training size -> triggers every hook
for h in hooks: h.remove()                                      # remove the hooks -> leave the model clean
for name, s in shapes:                                          # print the measured table -> (batch, channels, height, width)
    print(f"{name:11s} -> {s}")                                 # one row per block -> the layer table the project asks for
assert y.shape == (1, 1, 256, 512)                              # output = input size -> one prediction per input pixel
""")

# 9 ---------------------------------------------------------------------------------------------
step("9. The final model: U-Net with a pre-trained ResNet34 encoder",
     "Builds the ResNet34-U-Net and prints its parameter count and the output shape of every encoder stage.",
     "This is the model in the app: the ImageNet-pre-trained encoder already knows edges and textures, which raised test IoU from "
     "0.302 to 0.522.",
     "ResNet34-U-Net parameters: 24,349,441, then stem (1, 64, 128, 256) ... layer4 (bottleneck) (1, 512, 8, 16).",
     "بتبني الـ ResNet34-U-Net وبتطبع عدد الـ parameters ومقاس خرج كل مرحلة في الـ Encoder.",
     "ده الموديل اللي في الـ app: الـ Encoder المتدرّب على ImageNet عارف الحواف والملمس، فرفع الـ IoU من 0.302 لـ 0.522.",
     "عدد الـ parameters 24,349,441، وبعدها مقاس كل مرحلة من stem لحد layer4 (bottleneck) (1, 512, 8, 16).",
     """
from src.models.resnet_unet import ResNet34UNet               # the project's final architecture -> same code as the app

r_model = ResNet34UNet(pretrained=False)                      # build the structure only -> trained weights come from the checkpoint later
print(f"ResNet34-U-Net parameters: {sum(p.numel() for p in r_model.parameters()):,}")  # 24,349,441 -> about 3x the scratch U-Net
with torch.no_grad():                                         # no gradients -> only measuring shapes
    s0 = r_model.stem(torch.zeros(1, 3, 256, 512))            # 7x7 conv stride 2 -> H/2, first skip
    s1 = r_model.layer1(r_model.pool(s0))                     # max pool + residual blocks -> H/4, second skip
    s2 = r_model.layer2(s1); s3 = r_model.layer3(s2)          # strided residual stages -> H/8 and H/16, more skips
    b = r_model.layer4(s3)                                    # deepest stage -> H/32 = the bottleneck
for n, t in [("stem", s0), ("layer1", s1), ("layer2", s2), ("layer3", s3), ("layer4 (bottleneck)", b)]:  # each stage -> print its shape
    print(f"{n:20s} {tuple(t.shape)}")                        # (batch, channels, H, W) -> the decoder uses these as skips
""")

# 10 --------------------------------------------------------------------------------------------
step("10. Losses: BCE, Dice and Jaccard",
     "Computes BCE, Dice loss and BCE+Dice on a tiny example (with an ignored pixel), then IoU / Jaccard loss and Dice / Dice loss.",
     "Shows why we added Dice (overlap, insensitive to class imbalance) and that Jaccard loss is always ≥ Dice loss (stronger penalty).",
     "BCE 0.395 | Dice loss 0.344 | BCE+Dice 0.739, then IoU 0.333 -> Jaccard loss 0.667 | Dice 0.500 -> Dice loss 0.500.",
     "بتحسب BCE وDice loss وBCE+Dice على مثال صغير فيه بكسل متجاهل، وبعدين IoU وJaccard loss وDice وDice loss.",
     "بتوضح ليه ضفنا Dice (بيقيس التداخل ومش بيتأثر بعدم التوازن)، وإن Jaccard loss دايمًا أكبر من Dice loss (عقاب أشد).",
     "BCE 0.395 | Dice loss 0.344 | BCE+Dice 0.739، وبعدها IoU 0.333 يعني Jaccard loss 0.667، وDice 0.500 يعني Dice loss 0.500.",
     """
from src.training.losses import MaskedBCEWithLogits, SoftDiceLoss, BCEDiceLoss   # training losses -> all ignore label 255

target = torch.tensor([[[1, 1, 0, 0], [0, 0, 0, 255]]])          # tiny ground truth: 1 coral, 0 background, 255 ignore
logits = torch.tensor([[[[3.0, -1.0, 0.5, -3.0], [-2.0, -2.0, -2.0, 9.0]]]])  # model outputs before sigmoid -> one per pixel
bce = MaskedBCEWithLogits()(logits, target)                      # per-pixel loss -> averaged over labelled pixels only
dice = SoftDiceLoss()(logits, target)                            # 1 - soft Dice -> measures overlap, ignores class ratio
both = BCEDiceLoss()(logits, target)                             # BCE + Dice -> the combination that won on validation
print(f"BCE {bce:.3f} | Dice loss {dice:.3f} | BCE+Dice {both:.3f}")   # BCE+Dice equals the sum -> weight 1.0

p = (torch.sigmoid(logits[0, 0]) >= 0.5).int()                   # probability >= 0.5 -> hard coral / not-coral prediction
valid = target[0] != 255                                         # labelled pixels only -> the ignored pixel does not count
tp = ((p == 1) & (target[0] == 1) & valid).sum().item()          # true positives -> coral found
fp = ((p == 1) & (target[0] == 0) & valid).sum().item()          # false positives -> false alarms
fn = ((p == 0) & (target[0] == 1) & valid).sum().item()          # false negatives -> coral missed
iou, dsc = tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)      # IoU (Jaccard) and Dice -> the two overlap scores
print(f"IoU {iou:.3f} -> Jaccard loss {1 - iou:.3f} | Dice {dsc:.3f} -> Dice loss {1 - dsc:.3f}")  # Jaccard loss >= Dice loss
""")

# 11 --------------------------------------------------------------------------------------------
step("11. Metrics and the Dice–IoU identity",
     "Uses the project's metric code on a toy prediction: confusion counts, then accuracy, precision, recall, specificity, IoU, Dice.",
     "This is exactly the code that produced the test results; it also verifies Dice = 2·IoU/(1+IoU), which the project asks us to check.",
     "Confusion(tp=2, fp=1, fn=1, tn=2), the six metrics (IoU 0.5, Dice 0.667), then identity holds: True.",
     "بتستخدم كود المقاييس بتاع المشروع على توقع صغير: TP وFP وFN وTN، وبعدين accuracy وprecision وrecall وspecificity وIoU وDice.",
     "ده نفس الكود اللي طلّع نتايج الـ test، وبيتأكد من Dice = 2·IoU/(1+IoU) اللي المشروع طالب نتحقق منها.",
     "Confusion(tp=2, fp=1, fn=1, tn=2)، والست مقاييس (IoU 0.5 وDice 0.667)، وبعدها identity holds: True.",
     """
from src.evaluation.metrics import confusion, metrics_from_confusion, check_dice_iou_identity  # the evaluation code -> used on the test set

pred = np.array([[1, 1, 0, 0], [1, 0, 0, 1]])                    # toy prediction -> 1 = predicted coral
gt = np.array([[1, 0, 0, 255], [1, 1, 0, 255]])                  # toy ground truth -> 255 pixels are excluded
c = confusion(pred, gt)                                          # count TP / FP / FN / TN on labelled pixels -> the confusion matrix
mtr = metrics_from_confusion(c)                                  # all six metrics from the four counts
print(c)                                                         # Confusion(tp=2, fp=1, fn=1, tn=2)
print({k: round(v, 3) for k, v in mtr.items()})                  # accuracy, precision, recall, specificity, iou, dice
print("identity holds:", check_dice_iou_identity(mtr),           # Dice == 2*IoU/(1+IoU) and Dice >= IoU -> must be True
      "| 2*IoU/(1+IoU) =", round(2 * mtr['iou'] / (1 + mtr['iou']), 3))   # same value as Dice -> 0.667
""")

# 12 --------------------------------------------------------------------------------------------
step("12. One real training step",
     "Loads 4 augmented training images (if the local data cache exists) and runs 3 optimisation steps of a fresh U-Net with BCE+Dice.",
     "Shows the 6 steps of training (zero gradients, forward, loss, backward, clip, update) that run thousands of times in the real training.",
     "step 0 / 1 / 2 with a decreasing loss (about 1.61 → 1.47; fixed seed, so it repeats up to a tiny GPU rounding difference in the last decimal). Without the cache, a note that it is missing.",
     "بتحمّل 4 صور تدريب (لو الـ cache موجود) وبتعمل 3 خطوات تدريب لـ U-Net جديد بـ BCE+Dice.",
     "بتوضح الـ 6 خطوات بتوع التدريب (تصفير الـ gradients، forward، loss، backward، clip، update) اللي بتتكرر آلاف المرات في التدريب الحقيقي.",
     "step 0 و1 و2 والـ loss بيقل (حوالي 1.61 لحد 1.47؛ الـ seed ثابت فالأرقام بتتكرر، ماعدا فرق صغير جدًا في آخر رقم عشري على الـ GPU). ولو الـ cache مش موجود هتطلع رسالة بكده.",
     """
from src.data.dataset import CoralDataset                              # dataset class -> cached images + binary masks
from src.training.losses import build_loss                             # loss factory -> 'bce' or 'bce_dice'

proc = ROOT / cfg["preprocess"]["processed_root"]                      # data/processed -> built by scripts/prepare_data.py
if (proc / "index.csv").exists():                                      # the cache is local only (6 GB) -> skip politely if absent
    ds = CoralDataset(cfg, "train", proc, train=True, limit=4)         # 4 augmented training samples -> a tiny batch
    ds.tf.set_random_seed(0); torch.manual_seed(0)                     # fix augmentation + weight init -> repeatable numbers (GPU may differ in the last decimal)
    xb = torch.stack([ds[i][0] for i in range(4)]).to(device)          # images 4 x 3 x 256 x 512 -> on the GPU/CPU
    yb = torch.stack([ds[i][1] for i in range(4)]).to(device)          # masks 4 x 256 x 512 with {0, 1, 255}
    net = UNet().to(device)                                            # fresh model with random weights -> starts untrained
    opt = torch.optim.Adam(net.parameters(), lr=cfg["train"]["lr"])    # Adam with lr 1e-3 -> the optimiser used in training
    loss_fn = build_loss("bce_dice")                                   # BCE + Dice -> the loss that won on validation
    for step in range(3):                                              # 3 steps -> enough to see the loss move
        opt.zero_grad(set_to_none=True)                                # 1) clear old gradients -> they would otherwise add up
        logits = net(xb)                                               # 2) forward pass -> one logit per pixel
        loss = loss_fn(logits, yb)                                     # 3) loss on labelled pixels -> how wrong the model is
        loss.backward()                                                # 4) back-propagation -> gradient of the loss for every weight
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)          # 5) cap the gradient size -> avoids unstable jumps
        opt.step()                                                     # 6) update the weights -> the model learns a little
        print(f"step {step}: loss {loss.item():.4f}")                  # the loss decreases -> learning works
else:
    print("data cache not found: run scripts/prepare_data.py to rebuild it (the saved curves below are still real)")  # explain instead of crashing
""")

# 13 --------------------------------------------------------------------------------------------
step("13. The real training curves",
     "Plots validation IoU and training loss per epoch from the saved logs of the three real 40-epoch runs.",
     "Shows the loss comparison (BCE vs BCE+Dice) and the architecture comparison (scratch vs ResNet34) that decided the final model.",
     "Two charts: validation IoU (ResNet34 clearly highest, about 0.50) and training loss going down for each run.",
     "بترسم الـ validation IoU والـ training loss لكل epoch من سجلات التلات تجارب الحقيقية (40 epoch).",
     "بتوضح مقارنة الـ loss (BCE مقابل BCE+Dice) ومقارنة المعماريتين (من الصفر مقابل ResNet34) اللي حددوا الموديل النهائي.",
     "رسمتين: الـ validation IoU (الـ ResNet34 أعلى بوضوح، حوالي 0.50) والـ training loss بينزل في كل تجربة.",
     """
hist = {run: json.loads((ROOT / "checkpoints" / run / "history.json").read_text())   # per-epoch logs saved during training
        for run in ("bce", "bce_dice", "resnet34_unet")                              # the three real runs
        if (ROOT / "checkpoints" / run / "history.json").exists()}                   # logs are local -> use the figure otherwise
if hist:                                                                     # logs found -> draw the curves from raw numbers
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))                          # two side-by-side charts
    for run, h in hist.items():                                              # one line per run
        ep = [r["epoch"] for r in h]                                         # x axis -> epoch number
        ax[0].plot(ep, [r["val_iou"] for r in h], label=run)                 # validation IoU -> used for model selection
        ax[1].plot(ep, [r["train_loss"] for r in h], label=run)              # training loss -> should go down
    ax[0].set_title("validation IoU"); ax[1].set_title("training loss"); ax[0].legend(); plt.show()   # labels -> readable charts
else:
    plt.figure(figsize=(11, 7)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "training_curves_architectures.png"))  # saved figure
    plt.axis("off"); plt.show()                                              # show it -> same real curves
""")

# 14 --------------------------------------------------------------------------------------------
step("14. Results on the test set",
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
     """
res = json.loads((ROOT / "reports" / "test_results.json").read_text())            # saved by scripts/evaluate.py -> the real results
print(f"{'metric':12s} {'Otsu':>7s} {'U-Net':>7s} {'ResNet34':>9s}")               # table header
for k in ("iou", "dice", "precision", "recall", "specificity", "accuracy"):      # the metrics the project asks for
    print(f"{k:12s} {res['baseline']['per_image'][k]['mean']:7.3f} "              # Otsu baseline -> classical reference
          f"{res['test_per_image']['unet'][k]['mean']:7.3f} "                       # U-Net from scratch
          f"{res['test_per_image']['resnet34_unet'][k]['mean']:9.3f}")              # ResNet34-U-Net -> the final model
print("final model:", res["final_model"], "-", res["selection_reason"])         # why it was chosen -> validation only
print("Dice = 2IoU/(1+IoU) and Dice >= IoU on every test image:", res["dice_iou_identity_holds_every_image"])  # required check
print(f"accuracy of a model that NEVER predicts coral: {res['all_background_accuracy']['per_image_mean']:.3f}"   # trivial model -> finds no coral at all
      "  -> accuracy is misleading; IoU is our main metric")                      # why accuracy is not our metric
plt.figure(figsize=(14, 5)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "qualitative_predictions.png"))  # error maps
plt.axis("off"); plt.title("error maps: aqua = TP, orange = FP, violet = FN"); plt.show()   # where the model is right / wrong
""")

# 15 --------------------------------------------------------------------------------------------
step("15. Inference with the final model + post-processing",
     "Loads the final checkpoint, predicts the coral probability for the sample photo, thresholds it, measures coverage, regions "
     "and time, and draws the overlay and the mask.",
     "This is exactly what the web app does for every upload: same preprocessing, mask back at the original size, and the "
     "measurements the app shows.",
     "The model name and threshold 0.5, then: inference time in ms, coverage 16.8%, regions 13, largest region about 118,000 px; then the "
     "original / overlay / mask figure.",
     "بتحمّل الموديل النهائي، وبتتوقع احتمال المرجان للصورة، وبتطبّق العتبة، وبتحسب التغطية وعدد المناطق والوقت، وبترسم الـ overlay والـ mask.",
     "ده بالظبط اللي الـ app بيعمله مع كل صورة: نفس التجهيز، والـ mask يرجع لمقاس الصورة الأصلي، ونفس القياسات اللي بتظهر.",
     "اسم الموديل والعتبة 0.5، وبعدها: الوقت بالـ ms، والتغطية 16.8%، و13 منطقة، وأكبر منطقة حوالي 118,000 بكسل، ثم صورة الأصل والـ overlay والـ mask.",
     """
from src.inference.predictor import CoralPredictor                     # inference wrapper -> identical to the app
from src.postprocessing.postprocess import postprocess                 # threshold, morphology, connected components

predictor = CoralPredictor(ROOT / "checkpoints" / "best_model.pt")    # load weights + normalisation + tuned threshold -> no training needed
print("model:", predictor.selection.get("arch"), "| tuned threshold:", predictor.selection.get("threshold"))  # chosen on validation
t0 = time.perf_counter()                                               # start the clock -> measure inference time
prob = predictor.predict_proba(rgb)                                    # preprocess -> U-Net -> sigmoid -> resize back to 1024 x 2048
ms = (time.perf_counter() - t0) * 1000                                 # elapsed time in milliseconds -> shown in the app
mask, stats = postprocess(prob, threshold=predictor.selection.get("threshold", 0.5))  # binary mask + coverage / regions
print(f"inference {ms:.0f} ms on {predictor.device} | coverage {stats.coverage_pct:.1f}% | "   # the numbers the app displays
      f"regions {stats.n_regions} | largest region {stats.largest_region_px:,} px")   # pixels only -> no calibration for cm²

overlay = rgb.astype(np.float32).copy()                                # copy of the photo -> draw on it
overlay[mask == 1] = overlay[mask == 1] * 0.5 + np.array([255, 92, 141]) * 0.5   # blend pink on coral pixels -> 50% opacity overlay
fig, ax = plt.subplots(1, 3, figsize=(15, 3))                          # three panels side by side
ax[0].imshow(rgb); ax[0].set_title("original")                         # the input photo
ax[1].imshow(overlay.astype(np.uint8)); ax[1].set_title("coral overlay")  # what the user sees in the app
ax[2].imshow(mask, cmap="gray"); ax[2].set_title("binary mask")        # the downloadable PNG mask
for a in ax: a.axis("off")                                             # hide axes -> cleaner images
plt.show()                                                             # display the figure
""")

md("""
## 16. Deployment
- `streamlit_app.py` is the web app: upload or sample → mask, overlay with opacity slider, legend, coverage %, regions,
  inference time, PNG download. It uses the same `CoralPredictor` and `postprocess` as cell 15.
- Live: **https://coralvision-ai.streamlit.app** (CPU, about 0.2 s per image). Code: https://github.com/Mohab-Refaai/CoralVision-AI

<div dir="rtl">الـ app (ملف streamlit_app.py) بيستخدم نفس الكود اللي في خلية 15 بالظبط، ومنشور على Streamlit Cloud ومتاح لأي حد على اللينك،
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
