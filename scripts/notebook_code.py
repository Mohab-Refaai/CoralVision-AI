"""Code of the 15 walkthrough cells. Every line ends with  # WHAT: <what the line does> | WHY: <why we need it>."""

CODE = [
# 1. Setup ---------------------------------------------------------------------------------------------
r'''
import sys, json, time                     # WHAT: load Python's built-in sys, json and time modules | WHY: we need search paths, saved JSON results and a timer
from pathlib import Path                   # WHAT: import Path, an object for file paths | WHY: the same path code works on Windows and Linux

ROOT = Path.cwd().resolve()                # WHAT: get the full path of the folder the notebook runs in | WHY: it is our starting point to find the project files
if ROOT.name == "notebooks":               # WHAT: check whether we are inside the notebooks/ sub-folder | WHY: then the project root is one level up
    ROOT = ROOT.parent                     # WHAT: move one folder up | WHY: ROOT must point at the project root (where src/ and reports/ live)
sys.path.insert(0, str(ROOT))              # WHAT: add the project root to Python's module search path | WHY: so "from src... import ..." finds our own code

import numpy as np                         # WHAT: import NumPy as np | WHY: images and masks are NumPy arrays
import torch                               # WHAT: import PyTorch | WHY: it builds, trains and runs the U-Net
import matplotlib.pyplot as plt            # WHAT: import Matplotlib's plotting interface | WHY: to display images, masks and charts
import cv2                                 # WHAT: import OpenCV | WHY: fast image resizing, thresholding and morphology

from src.utils import load_config, seed_everything   # WHAT: import two project helpers | WHY: read the settings file and fix all random seeds

cfg = load_config(ROOT / "configs" / "config.yaml")  # WHAT: read configs/config.yaml into a dictionary | WHY: every setting (sizes, lr, threshold) comes from one file
seed_everything(cfg["project"]["seed"])               # WHAT: set the random seed of Python, NumPy and PyTorch to 42 | WHY: the same code gives the same results every time
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # WHAT: choose the GPU if one exists, otherwise the CPU | WHY: the GPU is much faster for neural networks
print("project root:", ROOT)                          # WHAT: print the project folder | WHY: confirms the paths are correct before we load files
print("device:", device, "| torch", torch.__version__)  # WHAT: print the device and the PyTorch version | WHY: documents the environment the results come from
''',

# 2. Dataset ---------------------------------------------------------------------------------------------
r'''
val_report = json.loads((ROOT / "reports" / "dataset_validation.json").read_text())  # WHAT: load the report written by our dataset validation script | WHY: shows the checks without re-reading the 6 GB of images
print("validation status:", val_report["status"])                                   # WHAT: print PASS or FAIL | WHY: PASS means every image and mask was readable and correctly paired
for split, r in val_report["splits"].items():                                       # WHAT: loop over the train, validation and test splits | WHY: to print one summary line per split
    print(f"{split:10s} images={r['rows_in_files']:5d}  sites={len(r['sites']):2d}  "  # WHAT: print the number of images and dive sites | WHY: these are the official split sizes we used
          f"unlabeled={r['unlabeled_pixel_share']:.1%}")                              # WHAT: print the share of unlabeled pixels | WHY: these pixels are ignored in training and metrics
print("site overlap between splits:", val_report["site_overlap"])                    # WHAT: print which dive sites appear in two splits | WHY: test must share no site with train, otherwise results are inflated (leakage)
''',

# 3. Binary mapping ---------------------------------------------------------------------------------------------
r'''
from src.data.class_mapping import STATE_GROUPS, coral_ids, build_binary_lut   # WHAT: import the project's class-mapping code | WHY: the notebook must use exactly the mapping used in training

for state, ids in STATE_GROUPS.items():                     # WHAT: loop over the coral groups (alive, bleached, dead, algae-covered) | WHY: to show how the 95 classes were grouped
    print(f"{state:14s} {len(ids):2d} classes")             # WHAT: print how many fine classes each group has | WHY: makes the grouping visible and checkable
coral = coral_ids(cfg["binary_task"]["coral_states"])        # WHAT: collect the class ids of the approved groups (alive + bleached) | WHY: these ids become "coral = 1"
print("coral classes used as 1:", len(coral))               # WHAT: print how many classes count as coral (44) | WHY: documents the exact definition of the target

lut = build_binary_lut(cfg["binary_task"]["coral_states"])  # WHAT: build a 256-entry lookup table that maps class id -> 0, 1 or 255 | WHY: converts a whole mask in one fast step
toy_mask = np.array([[0, 2, 3, 4], [14, 69, 65, 95]], np.uint8)  # WHAT: create a tiny mask with chosen class ids | WHY: one example of each rule (unlabeled, alive, bleached, dead, other)
print(toy_mask)                                              # WHAT: print the original class ids | WHY: the "before" picture
print(lut[toy_mask])                                         # WHAT: apply the lookup table and print the result | WHY: shows 255 = ignore, 1 = coral, 0 = not coral
''',

# 4. Class balance ---------------------------------------------------------------------------------------------
r'''
coral_states = cfg["binary_task"]["coral_states"]                               # WHAT: read which coral states count as coral (alive, bleached) | WHY: needed to add up the right pixel shares
for split, r in val_report["splits"].items():                                   # WHAT: loop over the three splits | WHY: to compare their class balance
    coral_all = sum(r["coral_pixel_share_by_state"][s] for s in coral_states)   # WHAT: add up the share of all pixels that are alive or bleached coral | WHY: raw amount of coral in the split
    labelled = 1 - r["unlabeled_pixel_share"]                                   # WHAT: compute the share of pixels that have a label | WHY: unlabeled pixels are ignored, so they must not count
    print(f"{split:10s} coral = {coral_all / labelled:.1%} of labelled pixels")  # WHAT: print coral as a share of labelled pixels | WHY: this is the real class balance the model sees

img = plt.imread(ROOT / "reports" / "figures" / "explore_pixel_balance.png")    # WHAT: load the class-balance chart made by explore_data.py | WHY: a picture of the imbalance is easier to present
plt.figure(figsize=(8, 3.2)); plt.imshow(img); plt.axis("off"); plt.show()     # WHAT: display the chart without axes | WHY: visual proof that background dominates
''',

# 5. Preprocessing + augmentation ---------------------------------------------------------------------------------------------
r'''
from PIL import Image                                                       # WHAT: import the Pillow image library | WHY: to open the JPG sample photo
from src.data.preprocessing import preprocess_for_model                    # WHAT: import the single preprocessing function | WHY: training, evaluation and the app all use it, so inputs always match
from src.data.dataset import build_train_transform                         # WHAT: import the augmentation pipeline builder | WHY: to show the random changes applied during training

sample_path = sorted((ROOT / "data" / "samples").glob("*.jpg"))[1]          # WHAT: pick the second sample image from data/samples | WHY: a real test-split photo to work with
rgb = np.asarray(Image.open(sample_path).convert("RGB"))                    # WHAT: open it and convert to an RGB NumPy array (H x W x 3) | WHY: this is the format the model code expects
print("original image:", rgb.shape)                                        # WHAT: print the image size | WHY: shows the full resolution, 1024 x 2048

cache_hw = cfg["preprocess"]["cache_size"]                                  # WHAT: read the first resize size (512 x 1024) | WHY: an anti-aliased halving before the final resize
input_hw = cfg["preprocess"]["input_size"]                                  # WHAT: read the network input size (256 x 512) | WHY: fits a 4 GB GPU and keeps the 2:1 shape of the photos
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]                    # WHAT: set the ImageNet colour mean and std | WHY: the pre-trained encoder of the final model expects these values
x = preprocess_for_model(rgb, cache_hw, input_hw, mean, std)                # WHAT: resize to 256 x 512 and normalise the colours | WHY: produces exactly what the network receives (3 x 256 x 512)
print("network input:", x.shape, "mean≈", x.mean().round(2), "std≈", x.std().round(2))  # WHAT: print the input shape, mean and std | WHY: values near 0 and 1 make training stable

tf = build_train_transform(cfg)                                             # WHAT: build the augmentation pipeline (crop, flips, rotation, colour) | WHY: more varied images make the model robust to new sites
tf.set_random_seed(0)                                                       # WHAT: fix the augmentation's random seed | WHY: this demonstration looks the same every time
fake_mask = np.zeros(rgb.shape[:2], np.uint8); fake_mask[300:700, 600:1400] = 1   # WHAT: draw a white rectangle as a stand-in mask | WHY: easy to see whether the mask moves with the image
small = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)          # WHAT: shrink the photo to the cached size with area interpolation | WHY: same input as during training
small_m = cv2.resize(fake_mask, (1024, 512), interpolation=cv2.INTER_NEAREST)  # WHAT: shrink the mask with nearest-neighbour | WHY: nearest never creates new label values
fig, ax = plt.subplots(2, 3, figsize=(12, 4))                               # WHAT: make a 2 x 3 grid of plots | WHY: images on the top row, their masks below
for i in range(3):                                                          # WHAT: repeat three times | WHY: to show three different random augmentations
    out = tf(image=small, mask=small_m)                                     # WHAT: augment image and mask in ONE call | WHY: both get exactly the same flip, rotation and crop
    ax[0, i].imshow(out["image"]); ax[0, i].axis("off")                     # WHAT: show the augmented photo | WHY: see the flips, rotation and colour change
    ax[1, i].imshow(out["mask"], cmap="gray"); ax[1, i].axis("off")         # WHAT: show its augmented mask | WHY: proves the mask still lines up with the photo
plt.suptitle("synchronized augmentation: image (top) and mask (bottom)"); plt.show()   # WHAT: add a title and display the grid | WHY: so the figure explains itself
''',

# 6. Otsu baseline ---------------------------------------------------------------------------------------------
r'''
from src.baseline.classical import otsu_segment                              # WHAT: import the classical Otsu baseline | WHY: same code that produced the baseline results in the report

work = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)           # WHAT: shrink the photo to 512 x 1024 | WHY: the same working size as the U-Net, for a fair comparison
base_mask = otsu_segment(work, "red_minus_blue", invert=False)               # WHAT: threshold the red-minus-blue colour with Otsu's automatic threshold | WHY: this colour feature scored best on validation
print("baseline predicts coral on", f"{base_mask.mean():.1%}", "of the image")   # WHAT: print the share of pixels Otsu calls coral | WHY: shows it marks far too much as coral
baseline = json.loads((ROOT / "reports" / "baseline" / "test_summary.json").read_text())  # WHAT: load the baseline's saved test results | WHY: real numbers on all 473 test images
print("baseline on the whole test set: IoU", round(baseline["per_image_mean"]["iou"]["mean"], 3),        # WHAT: print the baseline's mean IoU (overlap) | WHY: the score U-Net must beat
      "| precision", round(baseline["per_image_mean"]["precision"]["mean"], 3))                           # WHAT: print its precision | WHY: low precision = many false alarms
plt.figure(figsize=(10, 3)); plt.subplot(1, 2, 1); plt.imshow(work); plt.axis("off")                      # WHAT: draw the photo on the left | WHY: reference for judging Otsu's mask
plt.subplot(1, 2, 2); plt.imshow(base_mask, cmap="gray"); plt.title("Otsu mask"); plt.axis("off"); plt.show()  # WHAT: draw Otsu's mask on the right | WHY: shows how it confuses rock and sand with coral
''',

# 7. U-Net ---------------------------------------------------------------------------------------------
r'''
from torch import nn                                                        # WHAT: import PyTorch's layer module | WHY: provides Conv2d, BatchNorm2d, ReLU, MaxPool2d and more

class DoubleConv(nn.Sequential):                                            # WHAT: define the basic U-Net block as a sequence of layers | WHY: it is reused in the encoder, bottleneck and decoder
    """(3x3 conv -> BatchNorm -> ReLU) x 2; padding=1 keeps height and width."""
    def __init__(self, in_ch, out_ch):                                      # WHAT: the block takes input and output channel counts | WHY: every level of the U has a different width
        super().__init__(                                                   # WHAT: hand the layers below to nn.Sequential | WHY: Sequential runs them in this order
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),  # WHAT: 3x3 convolution with padding 1 | WHY: learns local patterns and keeps the size (Output = N)
            nn.BatchNorm2d(out_ch),                              # WHAT: normalise each channel's values | WHY: makes training stable and faster
            nn.ReLU(inplace=True),                               # WHAT: set negative values to 0 | WHY: the non-linearity lets the network learn complex shapes
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),  # WHAT: a second 3x3 convolution | WHY: two stacked 3x3 convs see a 5x5 area
            nn.BatchNorm2d(out_ch),                              # WHAT: normalise again | WHY: keeps the second conv's output stable
            nn.ReLU(inplace=True),                               # WHAT: second non-linearity | WHY: more expressive features
        )

class Up(nn.Module):                                                        # WHAT: define one decoder step | WHY: the decoder repeats it four times to go back up the U
    """Decoder step: learned x2 upsampling, concatenate the skip, DoubleConv."""
    def __init__(self, in_ch, out_ch):                                      # WHAT: channels coming from below and channels after this step | WHY: each step halves the channels
        super().__init__()                                                  # WHAT: initialise the parent nn.Module | WHY: PyTorch needs it to register the layers
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)  # WHAT: transposed convolution 2x2, stride 2 | WHY: doubles height and width with learned weights
        self.conv = DoubleConv(out_ch * 2, out_ch)                          # WHAT: a DoubleConv on twice the channels | WHY: the skip connection adds as many channels again
    def forward(self, x, skip):                                             # WHAT: x = deeper features, skip = encoder copy | WHY: the two inputs of a decoder step
        x = self.up(x)                                  # WHAT: upsample the deeper features x2 | WHY: to match the size of the skip
        x = torch.cat([skip, x], dim=1)                 # WHAT: stack the skip and the upsampled features along the channels | WHY: brings back the fine detail lost by pooling (skip connection)
        return self.conv(x)                             # WHAT: mix both with a DoubleConv | WHY: combines precise location (skip) with context (deep features)

class UNet(nn.Module):                                                      # WHAT: define the complete U-Net | WHY: encoder + bottleneck + decoder + output head
    """U-Net returning 1 logit per pixel."""
    def __init__(self, in_channels=3, base_filters=32, depth=4):            # WHAT: RGB input, 32 base filters, 4 levels | WHY: the configured design (7.8 M parameters)
        super().__init__()                                                  # WHAT: initialise nn.Module | WHY: required before adding layers
        widths = [base_filters * 2 ** i for i in range(depth + 1)]          # WHAT: compute the channel widths [32, 64, 128, 256, 512] | WHY: channels double at every level down
        self.encoders = nn.ModuleList()                                     # WHAT: create an empty list of encoder stages | WHY: ModuleList registers them as part of the model
        ch = in_channels                                                    # WHAT: start from 3 channels | WHY: the input is an RGB image
        for w in widths[:-1]:                                               # WHAT: loop over 32, 64, 128, 256 | WHY: one encoder stage per width
            self.encoders.append(DoubleConv(ch, w)); ch = w                 # WHAT: add a DoubleConv stage and update the channel count | WHY: each stage feeds the next
        self.pool = nn.MaxPool2d(2)                                         # WHAT: 2x2 max pooling | WHY: halves height and width between stages, with no parameters
        self.bottleneck = DoubleConv(widths[-2], widths[-1])                # WHAT: the deepest block, 256 -> 512 channels at 16 x 32 | WHY: holds the most global context
        self.decoders = nn.ModuleList(Up(widths[i + 1], widths[i]) for i in reversed(range(depth)))  # WHAT: four decoder steps 512->256->128->64->32 | WHY: the expanding path back to full size
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)                  # WHAT: a 1x1 convolution from 32 channels to 1 | WHY: one coral score (logit) per pixel
    def forward(self, x):                                                   # WHAT: how an image flows through the network | WHY: PyTorch calls this when we run model(x)
        skips = []                                       # WHAT: an empty list for the encoder outputs | WHY: the decoder needs them for the skip connections
        for enc in self.encoders:                        # WHAT: go through the 4 encoder stages | WHY: the contracting path of the U
            x = enc(x); skips.append(x)                  # WHAT: compute this stage's features and keep a copy | WHY: the copy is the skip for the matching decoder step
            x = self.pool(x)                             # WHAT: halve the size with max pooling | WHY: the next stage sees a larger part of the image
        x = self.bottleneck(x)                           # WHAT: run the bottleneck | WHY: summarises the whole scene at the lowest resolution
        for dec, skip in zip(self.decoders, reversed(skips)):  # WHAT: go up, pairing each decoder step with the same-size skip | WHY: this pairing is what makes it a U
            x = dec(x, skip)                             # WHAT: upsample, concatenate the skip, convolve | WHY: recovers the exact position of coral
        return self.head(x)                              # WHAT: return 1 logit per pixel | WHY: sigmoid + threshold are applied later, only at inference

model = UNet()                                                           # WHAT: build the U-Net with the default settings | WHY: the scratch model we trained
n_params = sum(p.numel() for p in model.parameters())                    # WHAT: count every learnable weight | WHY: reports the model size
from src.models.unet import UNet as ProjectUNet                          # WHAT: import the class that was actually trained | WHY: to compare it with the code above
assert n_params == sum(p.numel() for p in ProjectUNet().parameters())    # WHAT: stop with an error if the counts differ | WHY: guarantees this notebook shows the real model
print(f"parameters: {n_params:,}")                                       # WHAT: print the parameter count (7,763,041) | WHY: the number we quote in the report
''',

# 8. Shapes ---------------------------------------------------------------------------------------------
r'''
def conv_out(N, K, P, S):                       # WHAT: the size formula from the section | WHY: to check layer sizes by hand
    return (N - K + 2 * P) // S + 1             # WHAT: Output = floor((N - K + 2P) / S) + 1 | WHY: "//" is the floor in the formula
print("conv 3x3:", conv_out(256, 3, 1, 1),      # WHAT: 3x3 conv, P=1, S=1 gives 256 | WHY: shows 'same' padding keeps the size
      "| maxpool:", conv_out(256, 2, 0, 2),     # WHAT: 2x2 max pool, S=2 gives 128 | WHY: shows pooling halves the size
      "| transposed conv:", (16 - 1) * 2 - 2 * 0 + 2)   # WHAT: (N-1)*S - 2P + K = 32 for N=16 | WHY: shows the transposed conv doubles the size

shapes = []                                                     # WHAT: an empty list for (layer name, output shape) | WHY: it becomes the layer table
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.append((n, tuple(o.shape))))   # WHAT: attach a function that records each block's output shape | WHY: measures real shapes instead of guessing
         for n, m in [(f"encoder{i+1}", e) for i, e in enumerate(model.encoders)]            # WHAT: name the 4 encoder stages | WHY: so their shapes appear in the table
                     + [("bottleneck", model.bottleneck)]                                    # WHAT: add the bottleneck | WHY: the deepest level must be 16 x 32
                     + [(f"decoder{i+1}", d) for i, d in enumerate(model.decoders)]          # WHAT: name the 4 decoder steps | WHY: their sizes must double back up
                     + [("head", model.head)]]                                               # WHAT: add the output layer | WHY: it must give 1 channel at the input size
with torch.no_grad():                                           # WHAT: switch off gradient tracking | WHY: we only measure shapes, so it is faster
    y = model(torch.zeros(1, 3, 256, 512))                      # WHAT: run one blank image of the training size | WHY: triggers every hook once
for h in hooks: h.remove()                                      # WHAT: detach the recording functions | WHY: leaves the model unchanged
for name, s in shapes:                                          # WHAT: loop over the recorded shapes | WHY: print the table row by row
    print(f"{name:11s} -> {s}")                                 # WHAT: print (batch, channels, height, width) per block | WHY: the layer table the project asks for
assert y.shape == (1, 1, 256, 512)                              # WHAT: check the output shape | WHY: one prediction for every input pixel
''',

# 9. ResNet34-U-Net ---------------------------------------------------------------------------------------------
r'''
from src.models.resnet_unet import ResNet34UNet               # WHAT: import the final architecture | WHY: the same class the app uses

r_model = ResNet34UNet(pretrained=False)                      # WHAT: build the structure without downloading ImageNet weights | WHY: the trained weights are loaded later from our checkpoint
print(f"ResNet34-U-Net parameters: {sum(p.numel() for p in r_model.parameters()):,}")  # WHAT: count and print its parameters (24,349,441) | WHY: about 3x the scratch U-Net
with torch.no_grad():                                         # WHAT: switch off gradients | WHY: we only measure sizes
    s0 = r_model.stem(torch.zeros(1, 3, 256, 512))            # WHAT: 7x7 conv with stride 2 on a blank image | WHY: gives H/2, the first skip
    s1 = r_model.layer1(r_model.pool(s0))                     # WHAT: max pool, then 3 residual blocks | WHY: gives H/4, the second skip
    s2 = r_model.layer2(s1); s3 = r_model.layer3(s2)          # WHAT: two strided residual stages | WHY: give H/8 and H/16, the next skips
    b = r_model.layer4(s3)                                    # WHAT: the deepest residual stage | WHY: H/32 is the bottleneck of this model
for n, t in [("stem", s0), ("layer1", s1), ("layer2", s2), ("layer3", s3), ("layer4 (bottleneck)", b)]:  # WHAT: loop over the five stages | WHY: print each stage's size
    print(f"{n:20s} {tuple(t.shape)}")                        # WHAT: print (batch, channels, height, width) | WHY: shows how the encoder shrinks the image
''',

# 10. Losses ---------------------------------------------------------------------------------------------
r'''
from src.training.losses import MaskedBCEWithLogits, SoftDiceLoss, BCEDiceLoss   # WHAT: import the three losses used in training | WHY: all of them skip pixels labelled 255

target = torch.tensor([[[1, 1, 0, 0], [0, 0, 0, 255]]])          # WHAT: a tiny true mask: 1 coral, 0 background, 255 ignored | WHY: small enough to check every number by hand
logits = torch.tensor([[[[3.0, -1.0, 0.5, -3.0], [-2.0, -2.0, -2.0, 9.0]]]])  # WHAT: made-up model outputs before sigmoid | WHY: the loss works on these raw scores
bce = MaskedBCEWithLogits()(logits, target)                      # WHAT: BCE = mean over labelled pixels of -[y*log(p) + (1-y)*log(1-p)] | WHY: penalises every pixel separately
dice = SoftDiceLoss()(logits, target)                            # WHAT: Dice loss = 1 - 2*sum(p*y) / (sum(p) + sum(y)) on probabilities | WHY: penalises poor overlap, regardless of class ratio
both = BCEDiceLoss()(logits, target)                             # WHAT: BCE + 1.0 * Dice loss | WHY: the combination that won on validation (IoU 0.332 vs 0.308)
print(f"BCE {bce:.3f} | Dice loss {dice:.3f} | BCE+Dice {both:.3f}")   # WHAT: print the three loss values | WHY: shows that BCE+Dice is exactly their sum

p = (torch.sigmoid(logits[0, 0]) >= 0.5).int()                   # WHAT: sigmoid turns logits into probabilities, then >= 0.5 gives 1 or 0 | WHY: a hard coral / not-coral prediction
valid = target[0] != 255                                         # WHAT: True for labelled pixels, False for ignored ones | WHY: ignored pixels must not count in any metric
tp = ((p == 1) & (target[0] == 1) & valid).sum().item()          # WHAT: TP = count of pixels predicted coral AND truly coral | WHY: coral that was correctly found
fp = ((p == 1) & (target[0] == 0) & valid).sum().item()          # WHAT: FP = count predicted coral BUT truly background | WHY: false alarms
fn = ((p == 0) & (target[0] == 1) & valid).sum().item()          # WHAT: FN = count predicted background BUT truly coral | WHY: coral that was missed
iou, dsc = tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)      # WHAT: IoU = TP/(TP+FP+FN) and Dice = 2TP/(2TP+FP+FN) | WHY: the two overlap scores; neither uses TN
print(f"IoU {iou:.3f} -> Jaccard loss {1 - iou:.3f} | Dice {dsc:.3f} -> Dice loss {1 - dsc:.3f}")  # WHAT: print IoU, Jaccard loss = 1 - IoU, Dice, Dice loss = 1 - Dice | WHY: shows Jaccard loss >= Dice loss (it punishes harder)
''',

# 11. Metrics ---------------------------------------------------------------------------------------------
r'''
from src.evaluation.metrics import confusion, metrics_from_confusion, check_dice_iou_identity  # WHAT: import the project's metric functions | WHY: the same code produced all test results

pred = np.array([[1, 1, 0, 0], [1, 0, 0, 1]])                    # WHAT: a tiny predicted mask (1 = coral) | WHY: easy to count TP/FP/FN/TN by hand
gt = np.array([[1, 0, 0, 255], [1, 1, 0, 255]])                  # WHAT: the matching true mask, two pixels ignored (255) | WHY: shows ignored pixels are left out
c = confusion(pred, gt)                                          # WHAT: count TP, FP, FN and TN on labelled pixels | WHY: every metric is built from these four numbers
mtr = metrics_from_confusion(c)                                  # WHAT: compute accuracy, precision, recall, specificity, IoU and Dice | WHY: the six metrics the project asks for
print(c)                                                         # WHAT: print the four counts | WHY: Confusion(tp=2, fp=1, fn=1, tn=2), checkable by hand
formulas = {                                                     # WHAT: a dictionary with each metric's definition | WHY: printed next to its value
    "accuracy":    "(TP+TN)/(TP+FP+FN+TN)  share of all pixels that are right",  # WHAT: accuracy definition | WHY: looks good when background dominates, so it can mislead
    "precision":   "TP/(TP+FP)             of pixels called coral, share truly coral",  # WHAT: precision definition | WHY: measures false alarms
    "recall":      "TP/(TP+FN)             of real coral, share that was found",  # WHAT: recall definition | WHY: measures missed coral
    "specificity": "TN/(TN+FP)             of real background, share kept as background",  # WHAT: specificity definition | WHY: how clean the background stays
    "iou":         "TP/(TP+FP+FN)          overlap / union (Jaccard index)",  # WHAT: IoU definition | WHY: our main metric, ignores the easy TN
    "dice":        "2TP/(2TP+FP+FN)        = 2*IoU/(1+IoU), always >= IoU",  # WHAT: Dice definition | WHY: reported next to IoU, never compared with it
}
for k, v in mtr.items():                                         # WHAT: loop over the six computed metrics | WHY: one printed line each
    print(f"{k:12s} {v:.3f}   {formulas[k]}")                    # WHAT: print name, value, formula and meaning | WHY: e.g. IoU = 2/(2+1+1) = 0.500
print("identity holds:", check_dice_iou_identity(mtr),           # WHAT: check Dice = 2*IoU/(1+IoU) and Dice >= IoU | WHY: the project asks us to verify it
      "| 2*IoU/(1+IoU) =", round(2 * mtr['iou'] / (1 + mtr['iou']), 3))   # WHAT: compute Dice from IoU with the formula | WHY: gives 0.667, the same as Dice above
''',

# 12. Training step ---------------------------------------------------------------------------------------------
r'''
from src.data.dataset import CoralDataset                              # WHAT: import the dataset class | WHY: it loads cached images and turns masks into {0, 1, 255}
from src.training.losses import build_loss                             # WHAT: import the loss factory | WHY: returns 'bce' or 'bce_dice' by name, as in train.py

proc = ROOT / cfg["preprocess"]["processed_root"]                      # WHAT: path to data/processed | WHY: where prepare_data.py stored the resized images
if (proc / "index.csv").exists():                                      # WHAT: check whether that local cache exists | WHY: it is 6 GB and not on GitHub
    ds = CoralDataset(cfg, "train", proc, train=True, limit=4)         # WHAT: open 4 training samples with augmentation on | WHY: a tiny batch is enough to show one step
    ds.tf.set_random_seed(0); torch.manual_seed(0)                     # WHAT: fix the augmentation and weight-init seeds | WHY: repeatable numbers (the GPU may differ in the last decimal)
    xb = torch.stack([ds[i][0] for i in range(4)]).to(device)          # WHAT: stack 4 images into one tensor (4 x 3 x 256 x 512) on the device | WHY: the network processes a batch at once
    yb = torch.stack([ds[i][1] for i in range(4)]).to(device)          # WHAT: stack their masks (4 x 256 x 512, values 0/1/255) | WHY: the targets the loss compares against
    net = UNet().to(device)                                            # WHAT: create a new U-Net with random weights on the device | WHY: start untrained to see learning happen
    opt = torch.optim.Adam(net.parameters(), lr=cfg["train"]["lr"])    # WHAT: Adam optimiser with learning rate 1e-3 | WHY: the optimiser used in the real training
    loss_fn = build_loss("bce_dice")                                   # WHAT: BCE + Dice loss | WHY: the loss that won on validation
    for step in range(3):                                              # WHAT: repeat 3 training steps | WHY: enough to see the loss go down
        opt.zero_grad(set_to_none=True)                                # WHAT: 1) clear the previous gradients | WHY: otherwise they would add up across steps
        logits = net(xb)                                               # WHAT: 2) forward pass, one logit per pixel | WHY: the model's current guess
        loss = loss_fn(logits, yb)                                     # WHAT: 3) compute the loss on labelled pixels | WHY: measures how wrong the guess is
        loss.backward()                                                # WHAT: 4) back-propagation | WHY: computes how each weight should change to reduce the loss
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)          # WHAT: 5) limit the total gradient size to 1.0 | WHY: prevents unstable jumps
        opt.step()                                                     # WHAT: 6) update the weights with Adam | WHY: this is the actual learning
        print(f"step {step}: loss {loss.item():.4f}")                  # WHAT: print the loss of this step | WHY: a falling loss shows the model is learning
else:
    print("data cache not found: run scripts/prepare_data.py to rebuild it (the saved curves below are still real)")  # WHAT: explain what is missing and how to rebuild it | WHY: the notebook still runs on a GitHub copy
''',

# 13. Curves ---------------------------------------------------------------------------------------------
r'''
hist = {run: json.loads((ROOT / "checkpoints" / run / "history.json").read_text())   # WHAT: load each run's per-epoch log | WHY: plot the real curves without re-training
        for run in ("bce", "bce_dice", "resnet34_unet")                              # WHAT: the three real 40-epoch runs | WHY: covers both comparisons (loss and architecture)
        if (ROOT / "checkpoints" / run / "history.json").exists()}                   # WHAT: keep only logs that exist | WHY: they are local and not on GitHub
if hist:                                                                     # WHAT: if the logs were found | WHY: draw the curves from the raw numbers
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))                          # WHAT: two charts side by side | WHY: IoU and loss visible together
    for run, h in hist.items():                                              # WHAT: loop over the runs | WHY: one line per run, so they can be compared
        ep = [r["epoch"] for r in h]                                         # WHAT: the list of epoch numbers | WHY: the x axis
        ax[0].plot(ep, [r["val_iou"] for r in h], label=run)                 # WHAT: plot validation IoU per epoch | WHY: the score used to choose models
        ax[1].plot(ep, [r["train_loss"] for r in h], label=run)              # WHAT: plot training loss per epoch | WHY: it should go down as the model learns
    ax[0].set_title("validation IoU"); ax[1].set_title("training loss"); ax[0].legend(); plt.show()   # WHAT: add titles and a legend, then display | WHY: readable charts
else:                                                                        # WHAT: logs not found (e.g. a GitHub copy) | WHY: fall back to the saved figure
    plt.figure(figsize=(11, 7)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "training_curves_architectures.png"))  # WHAT: load the saved curves figure | WHY: same real curves as a picture
    plt.axis("off"); plt.show()                                              # WHAT: hide axes and display | WHY: a clean picture
''',

# 14. Results ---------------------------------------------------------------------------------------------
r'''
res = json.loads((ROOT / "reports" / "test_results.json").read_text())            # WHAT: load the saved test results from evaluate.py | WHY: the official numbers of the project
formula = {"iou": "TP/(TP+FP+FN)", "dice": "2TP/(2TP+FP+FN)", "precision": "TP/(TP+FP)",   # WHAT: the formula of each metric | WHY: printed next to each row of the table
           "recall": "TP/(TP+FN)", "specificity": "TN/(TN+FP)", "accuracy": "(TP+TN)/all"}  # WHAT: the remaining formulas | WHY: one per printed row
print(f"{'metric':12s} {'formula':16s} {'Otsu':>7s} {'U-Net':>7s} {'ResNet34':>9s}")   # WHAT: print the table header | WHY: columns for the three methods
for k in ("iou", "dice", "precision", "recall", "specificity", "accuracy"):      # WHAT: loop over the six metrics, IoU first | WHY: IoU is our main metric
    print(f"{k:12s} {formula[k]:16s} {res['baseline']['per_image'][k]['mean']:7.3f} "   # WHAT: print the metric name, formula and Otsu's mean | WHY: the classical reference
          f"{res['test_per_image']['unet'][k]['mean']:7.3f} "                       # WHAT: print the scratch U-Net's mean | WHY: the second model
          f"{res['test_per_image']['resnet34_unet'][k]['mean']:9.3f}")              # WHAT: print ResNet34-U-Net's mean | WHY: the final model
print("final model:", res["final_model"], "-", res["selection_reason"])         # WHAT: print which model was chosen and why | WHY: the choice was made on validation, not test
print("Dice = 2IoU/(1+IoU) and Dice >= IoU on every test image:", res["dice_iou_identity_holds_every_image"])  # WHAT: print the identity check over all 473 images | WHY: the project asks us to verify it
print(f"accuracy of a model that NEVER predicts coral: {res['all_background_accuracy']['per_image_mean']:.3f}"   # WHAT: print the accuracy of an all-background model | WHY: it finds no coral yet scores 0.858
      "  -> accuracy is misleading; IoU is our main metric")                      # WHAT: print the conclusion | WHY: explains why accuracy is not our main metric
plt.figure(figsize=(14, 5)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "qualitative_predictions.png"))  # WHAT: load and draw the error-map figure | WHY: shows TP, FP and FN on real images
plt.axis("off"); plt.title("error maps: aqua = TP, orange = FP, violet = FN"); plt.show()   # WHAT: add the colour legend as a title and display | WHY: so the map can be read correctly
''',

# 15. Inference ---------------------------------------------------------------------------------------------
r'''
from src.inference.predictor import CoralPredictor                     # WHAT: import the inference wrapper | WHY: the same class the web app uses
from src.postprocessing.postprocess import postprocess                 # WHAT: import post-processing (threshold, clean-up, regions) | WHY: turns probabilities into measurements

predictor = CoralPredictor(ROOT / "checkpoints" / "best_model.pt")    # WHAT: load the final model's weights, colour statistics and tuned threshold | WHY: ready to predict, no training needed
print("model:", predictor.selection.get("arch"), "| tuned threshold:", predictor.selection.get("threshold"))  # WHAT: print the model type and threshold | WHY: both were chosen on validation
t0 = time.perf_counter()                                               # WHAT: start a precise timer | WHY: to measure the inference time
prob = predictor.predict_proba(rgb)                                    # WHAT: preprocess, run the U-Net, sigmoid, resize back to 1024 x 2048 | WHY: one coral probability per original pixel
ms = (time.perf_counter() - t0) * 1000                                 # WHAT: elapsed time in milliseconds | WHY: the app shows this number
mask, stats = postprocess(prob, threshold=predictor.selection.get("threshold", 0.5))  # WHAT: threshold the probabilities and measure the mask | WHY: gives coverage %, regions and the largest region
print(f"inference {ms:.0f} ms on {predictor.device} | coverage {stats.coverage_pct:.1f}% | "   # WHAT: print time and coverage | WHY: the numbers the app displays
      f"regions {stats.n_regions} | largest region {stats.largest_region_px:,} px")   # WHAT: print region count and largest region | WHY: sizes are in pixels because the photos have no scale

overlay = rgb.astype(np.float32).copy()                                # WHAT: make a float copy of the photo | WHY: we will paint on it without changing the original
overlay[mask == 1] = overlay[mask == 1] * 0.5 + np.array([255, 92, 141]) * 0.5   # WHAT: blend pink into the coral pixels at 50% | WHY: the overlay the app shows
fig, ax = plt.subplots(1, 3, figsize=(15, 3))                          # WHAT: three panels side by side | WHY: compare input, overlay and mask
ax[0].imshow(rgb); ax[0].set_title("original")                         # WHAT: draw the original photo | WHY: the reference
ax[1].imshow(overlay.astype(np.uint8)); ax[1].set_title("coral overlay")  # WHAT: draw the photo with coral in pink | WHY: what the user sees in the app
ax[2].imshow(mask, cmap="gray"); ax[2].set_title("binary mask")        # WHAT: draw the black-and-white mask | WHY: what the user downloads as PNG
for a in ax: a.axis("off")                                             # WHAT: hide the axes of all panels | WHY: cleaner images
plt.show()                                                             # WHAT: display the figure | WHY: renders it in the notebook
''',
]
