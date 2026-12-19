"""Extra walkthrough cells (ResNet34-U-Net in full, its training step, the training loop, threshold tuning,
model comparison, both models on one image). Every line ends with  # WHAT: ... | WHY: ..."""

RESNET_CODE = r'''
from torchvision.models import ResNet34_Weights, resnet34   # WHAT: import the ResNet34 network and its ImageNet weights | WHY: our final encoder is a pre-trained ResNet34
from src.models.unet import DoubleConv                      # WHAT: reuse the DoubleConv block from section 7 | WHY: the decoder uses the same block as the standard U-Net

class UpBlock(nn.Module):                                   # WHAT: one decoder step of the ResNet34-U-Net | WHY: repeated 5 times to go back to full size
    """x2 learned upsampling, optional skip concatenation, DoubleConv."""
    def __init__(self, in_ch, skip_ch, out_ch):             # WHAT: channels from below, channels of the skip, channels out | WHY: ResNet skips have their own widths
        super().__init__()                                  # WHAT: initialise nn.Module | WHY: PyTorch needs it to register the layers
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)  # WHAT: transposed convolution 2x2, stride 2 | WHY: doubles height and width
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)    # WHAT: DoubleConv on upsampled + skip channels | WHY: fuses the encoder detail with the deeper features
    def forward(self, x, skip):                             # WHAT: x = deeper features, skip = encoder map or None | WHY: the last step has no skip
        x = self.up(x)                                      # WHAT: upsample x2 | WHY: match the size of the skip
        if skip is not None:                                # WHAT: only if a skip exists at this size | WHY: there is no full-resolution encoder map
            x = torch.cat([skip, x], dim=1)                 # WHAT: stack skip and upsampled features on the channel axis | WHY: brings back fine detail (skip connection)
        return self.conv(x)                                 # WHAT: mix them with two 3x3 convs | WHY: refined features at the new size

class ResNet34UNet(nn.Module):                              # WHAT: the final model = ResNet34 encoder + U-Net decoder | WHY: pre-trained features + precise masks
    """U-Net decoder on a ResNet34 encoder; returns logits (N, 1, H, W)."""
    def __init__(self, pretrained=True, decoder_channels=(256, 128, 64, 32, 16)):  # WHAT: use ImageNet weights or not, and the decoder widths | WHY: the 5 decoder steps halve the channels
        super().__init__()                                  # WHAT: initialise nn.Module | WHY: required before adding layers
        enc = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)  # WHAT: build ResNet34, with ImageNet weights if pretrained | WHY: starts from features that already know edges and textures
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # WHAT: 7x7 conv stride 2 + BatchNorm + ReLU | WHY: first features at H/2 (first skip, 64 channels)
        self.pool = enc.maxpool                             # WHAT: 3x3 max pool, stride 2 | WHY: down to H/4 before layer1
        self.layer1, self.layer2, self.layer3, self.layer4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4  # WHAT: the 4 residual stages (64, 128, 256, 512 channels) | WHY: H/4, H/8, H/16, H/32 (strided convs downsample)
        skips = (256, 128, 64, 64, 0)                       # WHAT: skip widths used by each decoder step: layer3, layer2, layer1, stem, none | WHY: must match the encoder maps
        ins = (512,) + tuple(decoder_channels[:-1])         # WHAT: input channels of each decoder step (512, 256, 128, 64, 32) | WHY: each step takes the previous step's output
        self.decoders = nn.ModuleList(UpBlock(i, s, o) for i, s, o in zip(ins, skips, decoder_channels))  # WHAT: build the 5 decoder steps | WHY: 5 up-steps undo the 5 downsamplings
        self.head = nn.Conv2d(decoder_channels[-1], 1, kernel_size=1)  # WHAT: 1x1 conv from 16 channels to 1 | WHY: one coral logit per pixel
    def forward(self, x):                                   # WHAT: how an image flows through the network | WHY: called by model(x)
        if x.shape[-2] % 32 or x.shape[-1] % 32:            # WHAT: check that H and W are multiples of 32 | WHY: 5 halvings must divide evenly (256 x 512 is fine)
            raise ValueError("input H, W must be divisible by 32")  # WHAT: stop with a clear message | WHY: a wrong size would break the skip concatenation
        s0 = self.stem(x)                                   # WHAT: stem features at H/2 | WHY: skip for the 4th decoder step
        s1 = self.layer1(self.pool(s0))                     # WHAT: max pool + layer1 at H/4 | WHY: skip for the 3rd decoder step
        s2 = self.layer2(s1)                                # WHAT: layer2 at H/8 | WHY: skip for the 2nd decoder step
        s3 = self.layer3(s2)                                # WHAT: layer3 at H/16 | WHY: skip for the 1st decoder step
        x = self.layer4(s3)                                 # WHAT: layer4 at H/32 | WHY: the bottleneck of this model (512 channels)
        for dec, skip in zip(self.decoders, (s3, s2, s1, s0, None)):  # WHAT: go up, pairing each step with its skip (the last has none) | WHY: the U shape
            x = dec(x, skip)                                # WHAT: upsample + concatenate + convolve | WHY: recovers the exact position of coral
        return self.head(x)                                 # WHAT: 1 logit per pixel | WHY: sigmoid + threshold come later, at inference

r_model = ResNet34UNet(pretrained=False)                    # WHAT: build the structure without downloading weights | WHY: we only check its size and shapes here
n_r = sum(p.numel() for p in r_model.parameters())          # WHAT: count its learnable weights | WHY: model size
from src.models.resnet_unet import ResNet34UNet as ProjectResNetUNet  # WHAT: import the class that was actually trained | WHY: to compare with the code above
assert n_r == sum(p.numel() for p in ProjectResNetUNet(pretrained=False).parameters())  # WHAT: stop with an error if the counts differ | WHY: guarantees this is the real model
print(f"ResNet34-U-Net parameters: {n_r:,}")                # WHAT: print the parameter count | WHY: about 3x the standard U-Net

r_shapes = []                                               # WHAT: empty list for (block, output shape) | WHY: becomes the layer table
names = [("stem", r_model.stem), ("layer1 (after maxpool)", r_model.layer1), ("layer2", r_model.layer2),   # WHAT: name the encoder blocks | WHY: their shapes go in the table
         ("layer3", r_model.layer3), ("layer4 (bottleneck)", r_model.layer4)] + \
        [(f"decoder{i+1}", d) for i, d in enumerate(r_model.decoders)] + [("head", r_model.head)]   # WHAT: add the 5 decoder steps and the head | WHY: show the way back up
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: r_shapes.append((n, tuple(o.shape)))) for n, m in names]  # WHAT: record each block's output shape | WHY: measured, not guessed
with torch.no_grad():                                       # WHAT: switch off gradients | WHY: only measuring shapes
    y = r_model(torch.zeros(1, 3, 256, 512))                # WHAT: run one blank image of the training size | WHY: fills the shape table
for h in hooks: h.remove()                                  # WHAT: detach the hooks | WHY: leave the model unchanged
for n, s in r_shapes:                                       # WHAT: loop over the measured shapes | WHY: print the table
    print(f"{n:24s} -> {s}")                                # WHAT: print (batch, channels, height, width) per block | WHY: encoder down to 8 x 16, decoder back to 256 x 512
assert y.shape == (1, 1, 256, 512)                          # WHAT: check the output size | WHY: one prediction per input pixel
'''

RESNET_TRAIN_CODE = r'''
from src.models.resnet_unet import IMAGENET_MEAN, IMAGENET_STD   # WHAT: the colour statistics of ImageNet | WHY: a pre-trained encoder must see colours normalised the way it was trained

if (proc / "index.csv").exists():                                # WHAT: check the local data cache | WHY: it is not on GitHub
    ds_r = CoralDataset(cfg, "train", proc, train=True, limit=4, norm=(IMAGENET_MEAN, IMAGENET_STD))  # WHAT: 4 augmented samples with ImageNet normalisation | WHY: the only data difference from the standard U-Net
    ds_r.tf.set_random_seed(0); torch.manual_seed(0)             # WHAT: fix the seeds | WHY: repeatable numbers
    xr = torch.stack([ds_r[i][0] for i in range(4)]).to(device)  # WHAT: batch of 4 images on the device | WHY: network input
    yr = torch.stack([ds_r[i][1] for i in range(4)]).to(device)  # WHAT: batch of 4 masks (0/1/255) | WHY: targets for the loss
    try:                                                          # WHAT: try to load ImageNet weights | WHY: they are downloaded once (83 MB) and cached
        rnet = ResNet34UNet(pretrained=True).to(device)           # WHAT: ResNet34-U-Net with pre-trained encoder, random decoder | WHY: exactly how the final model started training
    except Exception as e:                                        # WHAT: no internet and no cached weights | WHY: still show the mechanics
        print("ImageNet weights unavailable, using random init:", type(e).__name__)  # WHAT: say what happened | WHY: honest output
        rnet = ResNet34UNet(pretrained=False).to(device)          # WHAT: fall back to random weights | WHY: the training step still runs
    ropt = torch.optim.Adam(rnet.parameters(), lr=cfg["train"]["lr"])   # WHAT: Adam with lr 1e-3, same as the standard U-Net | WHY: fair comparison: only the encoder differs
    rloss = build_loss("bce_dice")                                # WHAT: BCE + Dice loss | WHY: same loss as the standard U-Net run
    for step in range(3):                                         # WHAT: 3 training steps | WHY: enough to see the loss move
        ropt.zero_grad(set_to_none=True)                          # WHAT: 1) clear old gradients | WHY: they would add up otherwise
        out = rnet(xr)                                            # WHAT: 2) forward pass through encoder and decoder | WHY: the current guess
        loss = rloss(out, yr)                                     # WHAT: 3) loss on labelled pixels | WHY: how wrong the guess is
        loss.backward()                                           # WHAT: 4) back-propagation through decoder AND pre-trained encoder | WHY: fine-tunes the encoder for coral
        torch.nn.utils.clip_grad_norm_(rnet.parameters(), 1.0)    # WHAT: 5) cap the gradient size | WHY: protects the pre-trained weights from big jumps
        ropt.step()                                               # WHAT: 6) update all weights | WHY: the actual learning
        print(f"step {step}: loss {loss.item():.4f}")             # WHAT: print this step's loss | WHY: compare with the standard U-Net's first steps
else:
    print("data cache not found: run scripts/prepare_data.py to rebuild it")  # WHAT: explain what is missing | WHY: the notebook still runs on a GitHub copy
'''

LOOP_CODE = r'''
from torch.utils.data import DataLoader                                 # WHAT: import PyTorch's batch loader | WHY: feeds batches to the model during training
from src.evaluation.metrics import batch_confusions, metrics_from_confusion   # WHAT: per-image confusion counts and metrics | WHY: validation IoU decides the best model

if (proc / "index.csv").exists():                                       # WHAT: check the local data cache | WHY: not on GitHub
    torch.manual_seed(0)                                                # WHAT: fix the seed | WHY: repeatable demo
    tr = CoralDataset(cfg, "train", proc, train=True, limit=16)        # WHAT: 16 training samples with augmentation | WHY: a tiny version of the 1,790-image training set
    va = CoralDataset(cfg, "validation", proc, train=False, limit=8)   # WHAT: 8 validation samples without augmentation | WHY: validation must be measured on unchanged images
    tr.tf.set_random_seed(0)                                            # WHAT: fix the augmentation seed | WHY: repeatable demo
    train_loader = DataLoader(tr, batch_size=8, shuffle=True)           # WHAT: batches of 8, shuffled every epoch | WHY: the batch size used in real training
    val_loader = DataLoader(va, batch_size=8, shuffle=False)            # WHAT: validation batches in a fixed order | WHY: comparable scores across epochs
    net = UNet().to(device)                                             # WHAT: a new standard U-Net | WHY: train it from scratch
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)                   # WHAT: Adam, learning rate 1e-3 | WHY: the project's optimiser
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)  # WHAT: halve the lr when val IoU stops improving for 3 epochs | WHY: smaller steps when progress stalls
    loss_fn = build_loss("bce_dice")                                    # WHAT: BCE + Dice | WHY: the loss chosen on validation
    best_iou, best_state, bad, patience = -1.0, None, 0, 8              # WHAT: best score so far, best weights, epochs without improvement, early-stopping limit | WHY: state of the training loop
    for epoch in range(1, 4):                                           # WHAT: 3 epochs here (the real runs used up to 40) | WHY: enough to show the mechanics
        net.train()                                                     # WHAT: switch to training mode | WHY: BatchNorm uses batch statistics while training
        for x, y, _ in train_loader:                                    # WHAT: loop over the training batches | WHY: one epoch = every training image once
            x, y = x.to(device), y.to(device)                           # WHAT: move the batch to the GPU/CPU | WHY: data and model must be on the same device
            opt.zero_grad(set_to_none=True)                             # WHAT: clear old gradients | WHY: they would add up otherwise
            loss = loss_fn(net(x), y)                                   # WHAT: forward pass + loss | WHY: how wrong the model is on this batch
            loss.backward()                                             # WHAT: back-propagation | WHY: gradients for every weight
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)       # WHAT: cap the gradient size | WHY: stable training
            opt.step()                                                  # WHAT: update the weights | WHY: learning
        net.eval()                                                      # WHAT: switch to evaluation mode | WHY: BatchNorm uses its stored statistics, no randomness
        ious = []                                                       # WHAT: list of per-image validation IoUs | WHY: averaged into one score
        with torch.no_grad():                                           # WHAT: no gradients during validation | WHY: faster, and validation must not change the weights
            for x, y, _ in val_loader:                                  # WHAT: loop over validation batches | WHY: measure on images not used for training
                cs = batch_confusions(net(x.to(device)), y.to(device))  # WHAT: TP/FP/FN/TN for every image at threshold 0.5 | WHY: per-image metrics, as in the project
                ious += [metrics_from_confusion(c)["iou"] for c in cs]  # WHAT: IoU = TP/(TP+FP+FN) of each image | WHY: the model-selection metric
        val_iou = float(np.mean(ious))                                  # WHAT: mean validation IoU of this epoch | WHY: one number to compare epochs
        sched.step(val_iou)                                             # WHAT: tell the scheduler the new score | WHY: it lowers the lr if the score stalls
        if val_iou > best_iou:                                          # WHAT: did this epoch beat the best so far? | WHY: we keep only the best model
            best_iou, bad = val_iou, 0                                  # WHAT: record the new best and reset the counter | WHY: early stopping counts epochs without improvement
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}  # WHAT: copy the weights of the best epoch | WHY: the real code saves this to checkpoints/<run>/best.pt
        else:                                                           # WHAT: no improvement this epoch | WHY: count towards early stopping
            bad += 1                                                    # WHAT: one more epoch without improvement | WHY: stop when it reaches the patience
        print(f"epoch {epoch}: train loss {loss.item():.4f} | val IoU {val_iou:.4f} | lr {opt.param_groups[0]['lr']:.0e}"   # WHAT: print loss, validation IoU and learning rate | WHY: the same log line the real training writes
              f"{'  * best' if bad == 0 else ''}")                      # WHAT: mark the best epoch with * | WHY: shows which weights would be kept
        if bad >= patience:                                             # WHAT: no improvement for 8 epochs? | WHY: early stopping avoids wasting time and overfitting
            print("early stopping"); break                              # WHAT: stop training | WHY: further epochs are not helping
    print(f"best validation IoU in this demo: {best_iou:.4f}")          # WHAT: print the best score | WHY: the checkpoint that would be kept
    print("note: 16 images x 3 epochs is far too little to learn coral; the real runs used 1,790 images for 40 epochs")  # WHAT: put the tiny numbers in context | WHY: so nobody reads the demo IoU as a model result
else:
    print("data cache not found: run scripts/prepare_data.py to rebuild it")  # WHAT: explain what is missing | WHY: the notebook still runs on a GitHub copy
'''

THRESHOLD_CODE = r'''
from src.inference.predictor import CoralPredictor                     # WHAT: import the class that loads a trained checkpoint | WHY: we need the trained final network
if (proc / "index.csv").exists():                                       # WHAT: check the local data cache | WHY: not on GitHub
    from src.models.resnet_unet import IMAGENET_MEAN, IMAGENET_STD      # WHAT: ImageNet colour statistics | WHY: the final model's input normalisation
    final = CoralPredictor(ROOT / "checkpoints" / "best_model.pt").model  # WHAT: the trained final network | WHY: tune its threshold
    vds = CoralDataset(cfg, "validation", proc, train=False, limit=20, norm=(IMAGENET_MEAN, IMAGENET_STD))  # WHAT: 20 validation images, no augmentation | WHY: thresholds are tuned on validation, never on test
    probs, gts = [], []                                                 # WHAT: lists for probabilities and true masks | WHY: compute once, test many thresholds
    with torch.no_grad():                                               # WHAT: no gradients | WHY: inference only
        for i in range(len(vds)):                                       # WHAT: loop over the validation images | WHY: predict each one
            x, y, _ = vds[i]                                            # WHAT: image tensor and its mask | WHY: input and ground truth
            p = torch.sigmoid(final(x[None].to(final.head.weight.device)))[0, 0].float().cpu().numpy()  # WHAT: coral probability per pixel | WHY: the threshold is applied to these
            probs.append(p); gts.append(y.numpy())                      # WHAT: store them | WHY: reused for every threshold
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)               # WHAT: candidate thresholds 0.10, 0.15, ..., 0.90 | WHY: the same grid as scripts/evaluate.py
    mean_iou = []                                                       # WHAT: one mean IoU per threshold | WHY: to find the best one
    for t in thresholds:                                                # WHAT: try every threshold | WHY: pick the one with the best overlap
        ious = [metrics_from_confusion(confusion((p >= t).astype(np.uint8), g))["iou"] for p, g in zip(probs, gts)]  # WHAT: IoU of every image at this threshold | WHY: per-image metric, as in the project
        mean_iou.append(np.mean(ious))                                  # WHAT: average over the images | WHY: one score per threshold
    best_t = thresholds[int(np.argmax(mean_iou))]                       # WHAT: the threshold with the highest mean IoU | WHY: the tuned threshold
    print(f"on these 20 validation images the best threshold is {best_t:.2f} (IoU {max(mean_iou):.3f}); "   # WHAT: print the best threshold on this small sample | WHY: shows how tuning works
          f"at 0.50 the IoU is {mean_iou[list(thresholds).index(0.5)]:.3f}")  # WHAT: print the IoU at the default 0.50 | WHY: compare with the tuned value
    print("note: 20 images give an unstable optimum; the official sweep below uses all 170 validation images at full resolution")  # WHAT: explain why this differs from the official value | WHY: tuning on a small sample is not reliable
else:
    print("data cache not found: showing the saved full-validation result only")  # WHAT: explain the fallback | WHY: still shows the real result
tun = json.loads((ROOT / "reports" / "test_results.json").read_text())["validation_tuning"]  # WHAT: load the saved sweep over all 170 validation images | WHY: the official tuning result
print("full validation set (170 images):", {a: (tun[a]["best_threshold"], round(tun[a]["val_iou_tuned"], 4)) for a in tun})  # WHAT: print each model's tuned threshold and IoU | WHY: these values were used on the test set
plt.figure(figsize=(8, 4)); plt.imshow(plt.imread(ROOT / "reports" / "figures" / "threshold_tuning_validation.png")); plt.axis("off"); plt.show()  # WHAT: show the saved tuning curves of both models | WHY: visual proof of the choice
'''

COMPARE_CODE = r'''
res = json.loads((ROOT / "reports" / "test_results.json").read_text())   # WHAT: load all saved results | WHY: every number in this table is real
eff, tun, tst = res["efficiency"], res["validation_tuning"], res["test_per_image"]   # WHAT: speed/size, validation tuning, test metrics | WHY: the three groups of the comparison
rows = [                                                                  # WHAT: one tuple per table row: name, standard U-Net value, ResNet34 value | WHY: build the table in one place
    ("encoder", "random init, 4 x DoubleConv + max-pool", "ResNet34 pre-trained on ImageNet"),
    ("input normalisation", "train-split mean/std", "ImageNet mean/std"),
    ("parameters", f"{eff['unet']['params']:,}", f"{eff['resnet34_unet']['params']:,}"),
    ("weights size (fp32)", f"{eff['unet']['weights_mb_fp32']:.1f} MB", f"{eff['resnet34_unet']['weights_mb_fp32']:.1f} MB"),
    ("training time (RTX 2050)", f"{eff['unet']['train_time_min']:.0f} min", f"{eff['resnet34_unet']['train_time_min']:.0f} min"),
    ("best epoch / epochs run", f"{eff['unet']['best_epoch']} / {eff['unet']['epochs_run']}", f"{eff['resnet34_unet']['best_epoch']} / {eff['resnet34_unet']['epochs_run']}"),
    ("val IoU at threshold 0.5", f"{tun['unet']['val_iou_at_0.5']:.3f}", f"{tun['resnet34_unet']['val_iou_at_0.5']:.3f}"),
    ("tuned threshold (validation)", f"{tun['unet']['best_threshold']:.2f}", f"{tun['resnet34_unet']['best_threshold']:.2f}"),
    ("val IoU at tuned threshold", f"{tun['unet']['val_iou_tuned']:.3f}", f"{tun['resnet34_unet']['val_iou_tuned']:.3f}"),
    ("test IoU = TP/(TP+FP+FN)", f"{tst['unet']['iou']['mean']:.3f}", f"{tst['resnet34_unet']['iou']['mean']:.3f}"),
    ("test Dice = 2TP/(2TP+FP+FN)", f"{tst['unet']['dice']['mean']:.3f}", f"{tst['resnet34_unet']['dice']['mean']:.3f}"),
    ("test precision = TP/(TP+FP)", f"{tst['unet']['precision']['mean']:.3f}", f"{tst['resnet34_unet']['precision']['mean']:.3f}"),
    ("test recall = TP/(TP+FN)", f"{tst['unet']['recall']['mean']:.3f}", f"{tst['resnet34_unet']['recall']['mean']:.3f}"),
    ("coverage error per image", f"{res['coverage_mae_pct_points']['unet']:.1f} pp", f"{res['coverage_mae_pct_points']['resnet34_unet']:.1f} pp"),
    ("CPU time per image", f"{eff['unet']['cpu_latency_ms_median']:.0f} ms", f"{eff['resnet34_unet']['cpu_latency_ms_median']:.0f} ms"),
    ("GPU time per image", f"{res['gpu_latency_ms_median_end_to_end']['unet']:.0f} ms", f"{res['gpu_latency_ms_median_end_to_end']['resnet34_unet']:.0f} ms"),
]
print(f"{'':30s} {'Standard U-Net (scratch)':>40s} {'ResNet34-U-Net (final)':>34s}")   # WHAT: print the header | WHY: names the two columns
for name, a, b in rows:                                                   # WHAT: loop over the rows | WHY: print the comparison line by line
    print(f"{name:30s} {a:>40s} {b:>34s}")                                # WHAT: print one aligned row | WHY: easy side-by-side reading
print("\nselection rule (fixed before testing):", res["selection_reason"])  # WHAT: print why ResNet34 was chosen | WHY: chosen on validation IoU, not on test
'''

SIDE_CODE = r'''
from src.inference.predictor import CoralPredictor                    # WHAT: import the checkpoint loader | WHY: to run both trained models
from src.data.parquet_source import load_stems                        # WHAT: read one image and its true mask from the original dataset files | WHY: the samples folder has no masks
from src.data.class_mapping import build_binary_lut                    # WHAT: the 95-class -> binary table from section 3 | WHY: to turn the true mask into coral / not coral

ck_unet = ROOT / "checkpoints" / "bce_dice" / "best.pt"               # WHAT: the best standard U-Net (BCE+Dice run) | WHY: the second model to compare
raw = ROOT / cfg["dataset"]["root"]                                    # WHAT: the original dataset folder | WHY: holds the true test masks
stem = sample_path.stem                                                # WHAT: the sample's name (site + frame) | WHY: find the same image in the test split
if ck_unet.exists() and (raw / "data").exists():                       # WHAT: both are local only (not on GitHub) | WHY: skip politely if missing
    tun = res["validation_tuning"]                                     # WHAT: each model's validation-tuned threshold | WHY: compare each model at its own best setting
    s = load_stems(raw, "test", {stem})[stem]                          # WHAT: load the photo and its 95-class mask | WHY: the ground truth for this image
    gt = build_binary_lut(cfg["binary_task"]["coral_states"])[s.label] # WHAT: convert to 1 coral / 0 not coral / 255 ignore | WHY: what both models are judged against
    preds = {"U-Net (scratch)": CoralPredictor(ck_unet), "ResNet34-U-Net": CoralPredictor(ROOT / "checkpoints" / "best_model.pt")}  # WHAT: load both trained models | WHY: same image, same code, two models
    thr = {"U-Net (scratch)": tun["unet"]["best_threshold"], "ResNet34-U-Net": tun["resnet34_unet"]["best_threshold"]}  # WHAT: 0.25 and 0.50 | WHY: each model's own tuned threshold
    def err_map(g, p):                                                 # WHAT: colour each pixel by its outcome | WHY: the error maps the project asks for
        e = np.full((*g.shape, 3), 45, np.uint8)                       # WHAT: start dark grey (TN) | WHY: correct background stays dark
        e[(g == 1) & (p == 1)] = (0, 184, 148)                         # WHAT: aqua for TP | WHY: coral correctly found
        e[(g == 0) & (p == 1)] = (244, 114, 48)                        # WHAT: orange for FP | WHY: false alarms
        e[(g == 1) & (p == 0)] = (106, 76, 226)                        # WHAT: violet for FN | WHY: coral missed
        e[g == 255] = (200, 200, 200)                                  # WHAT: light grey for unlabeled | WHY: ignored in all metrics
        return e                                                       # WHAT: the coloured map | WHY: to draw it
    fig, ax = plt.subplots(1, 3, figsize=(16, 3))                      # WHAT: three panels | WHY: truth, U-Net, ResNet34 side by side
    shown = s.image.copy(); shown[gt == 1] = (shown[gt == 1] * 0.5 + np.array([255, 92, 141]) * 0.5).astype(np.uint8)  # WHAT: paint the true coral pink | WHY: the reference picture
    ax[0].imshow(shown); ax[0].set_title("ground truth (pink = coral)")   # WHAT: draw the truth | WHY: what a perfect model would mark
    for k, (name, pr) in enumerate(preds.items(), start=1):            # WHAT: loop over the two models | WHY: same steps for both
        m = (pr.predict_proba(s.image) >= thr[name]).astype(np.uint8)  # WHAT: predict and apply the model's threshold | WHY: the binary mask at original size
        mm = metrics_from_confusion(confusion(m, gt))                  # WHAT: IoU and Dice on this image | WHY: a per-image score, as the project asks
        ax[k].imshow(err_map(gt, m))                                   # WHAT: draw the error map | WHY: see where each model is right or wrong
        ax[k].set_title(f"{name}: IoU {mm['iou']:.3f}, Dice {mm['dice']:.3f}")   # WHAT: put the scores in the title | WHY: numbers next to the picture
        print(f"{name:16s} threshold {thr[name]:.2f} | IoU {mm['iou']:.3f} | Dice {mm['dice']:.3f} | precision {mm['precision']:.3f} | recall {mm['recall']:.3f}")  # WHAT: print the per-image metrics | WHY: exact values
    for a in ax: a.axis("off")                                         # WHAT: hide the axes | WHY: cleaner images
    plt.suptitle("same test image, both models: aqua = TP, orange = FP, violet = FN, grey = unlabeled"); plt.show()   # WHAT: add the legend and display | WHY: read the colours correctly
else:
    print("needs checkpoints/bce_dice/best.pt and the raw dataset (local only); see reports/figures/qualitative_predictions.png")  # WHAT: explain the fallback | WHY: the notebook still runs on a GitHub copy
'''

CONFUSION_CODE = r'''
base = json.loads((ROOT / "reports" / "baseline" / "test_summary.json").read_text())   # WHAT: load the baseline's saved test results | WHY: it holds the baseline's pooled TP/FP/FN/TN
res = json.loads((ROOT / "reports" / "test_results.json").read_text())                 # WHAT: load the U-Net and ResNet34 test results | WHY: they hold both models' pooled counts
conf = {"Otsu baseline": base["pooled_confusion"],                                     # WHAT: baseline counts summed over all 473 test images | WHY: the classical reference
        "U-Net (scratch)": res["test_pooled_confusion"]["unet"],                       # WHAT: standard U-Net counts | WHY: second model
        "ResNet34-U-Net (final)": res["test_pooled_confusion"]["resnet34_unet"]}       # WHAT: final model counts | WHY: the model used in the app

print(f"{'':24s} {'TP':>13s} {'FP':>13s} {'FN':>13s} {'TN':>13s}")                    # WHAT: print the table header | WHY: one column per outcome
for name, c in conf.items():                                                           # WHAT: loop over the three methods | WHY: one row each
    total = sum(c.values())                                                            # WHAT: number of labelled test pixels | WHY: to turn counts into percentages
    print(f"{name:24s} " + " ".join(f"{c[k]:>13,}" for k in ("tp", "fp", "fn", "tn")))  # WHAT: print the four pixel counts | WHY: the raw confusion matrix
    print(f"{'':24s} " + " ".join(f"{c[k] / total:>13.1%}" for k in ("tp", "fp", "fn", "tn")))  # WHAT: print them as % of all labelled pixels | WHY: easier to compare methods

for name, c in conf.items():                                                           # WHAT: recompute the metrics from the pooled counts | WHY: shows how every metric comes from TP/FP/FN/TN
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]                                # WHAT: unpack the four counts | WHY: shorter formulas below
    iou = tp / (tp + fp + fn)                                                          # WHAT: IoU = TP / (TP + FP + FN) | WHY: overlap ÷ union, our main metric
    dice = 2 * tp / (2 * tp + fp + fn)                                                 # WHAT: Dice = 2TP / (2TP + FP + FN) | WHY: the second overlap metric
    acc = (tp + tn) / (tp + fp + fn + tn)                                              # WHAT: accuracy = (TP + TN) / all | WHY: dominated by the large TN count
    print(f"{name:24s} pooled IoU {iou:.3f} | Dice {dice:.3f} | accuracy {acc:.3f} | precision {tp / (tp + fp):.3f} | recall {tp / (tp + fn):.3f}")  # WHAT: print the pooled metrics | WHY: must equal the saved pooled values

fig, ax = plt.subplots(1, 3, figsize=(15, 4))                                          # WHAT: three heat maps side by side | WHY: compare the three methods at a glance
for a, (name, c) in zip(ax, conf.items()):                                             # WHAT: one panel per method | WHY: same layout for each
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)                # WHAT: 2 x 2 matrix: rows = truth, columns = prediction | WHY: the standard confusion-matrix layout
    a.imshow(m / m.sum(), cmap="Blues", vmin=0, vmax=0.9)                              # WHAT: colour each cell by its share of pixels | WHY: darker = more pixels
    for i in range(2):                                                                 # WHAT: loop over the two truth rows | WHY: write a label in every cell
        for j in range(2):                                                             # WHAT: loop over the two prediction columns | WHY: same
            lab = [["TN", "FP"], ["FN", "TP"]][i][j]                                   # WHAT: the name of this cell | WHY: so the matrix explains itself
            a.text(j, i, f"{lab}\n{m[i, j] / 1e6:.1f} M px\n{m[i, j] / m.sum():.1%}", ha="center", va="center",   # WHAT: write label, millions of pixels and % in the cell | WHY: exact numbers on the picture
                   color="white" if m[i, j] / m.sum() > 0.45 else "black", fontsize=10)  # WHAT: white text on dark cells, black on light | WHY: readable numbers
    a.set_xticks([0, 1], ["pred: not coral", "pred: coral"]); a.set_yticks([0, 1], ["true: not coral", "true: coral"])  # WHAT: name the axes | WHY: rows = truth, columns = prediction
    a.set_title(name)                                                                  # WHAT: title = method name | WHY: know which panel is which
plt.suptitle("test-set confusion matrices (all 473 images, labelled pixels only)"); plt.tight_layout(); plt.show()   # WHAT: add a title and display | WHY: the confusion matrix the project asks for
'''

TABLES_CODE = r'''
import pandas as pd                                                                    # WHAT: import pandas | WHY: shows results as clean tables
from IPython.display import display                                                    # WHAT: import Jupyter's display function | WHY: renders a DataFrame as a formatted table

methods = {"Otsu baseline": base["per_image_mean"], "U-Net (scratch)": res["test_per_image"]["unet"],   # WHAT: per-image statistics of each method | WHY: mean, std and median per metric
           "ResNet34-U-Net (final)": res["test_per_image"]["resnet34_unet"]}             # WHAT: the final model's per-image statistics | WHY: third column of the table
pooled = {"Otsu baseline": base["pooled_metrics"], "U-Net (scratch)": res["test_pooled"]["unet"],      # WHAT: pooled metrics (all test pixels together) | WHY: the second way to aggregate
          "ResNet34-U-Net (final)": res["test_pooled"]["resnet34_unet"]}                # WHAT: the final model's pooled metrics | WHY: third column of the table
rows = []                                                                              # WHAT: list of table rows | WHY: becomes Table A
for k, f in [("iou", "TP/(TP+FP+FN)"), ("dice", "2TP/(2TP+FP+FN)"), ("precision", "TP/(TP+FP)"),   # WHAT: each metric with its formula | WHY: definitions next to the numbers
             ("recall", "TP/(TP+FN)"), ("specificity", "TN/(TN+FP)"), ("accuracy", "(TP+TN)/all")]:   # WHAT: the remaining metrics and formulas | WHY: all six metrics the project asks for
    row = {"metric": k, "formula": f}                                                  # WHAT: start the row with name and formula | WHY: readable first columns
    for name in methods:                                                               # WHAT: add each method's numbers | WHY: compare methods side by side
        s = methods[name][k]                                                           # WHAT: per-image mean, std and median of this metric | WHY: how results vary between images
        row[f"{name}: mean ± std"] = f"{s['mean']:.3f} ± {s['std']:.3f}"              # WHAT: mean ± standard deviation over the 473 images | WHY: the headline number and its spread
        row[f"{name}: median"] = round(s["median"], 3)                                 # WHAT: median over the images | WHY: robust to a few very bad or very good images
        row[f"{name}: pooled"] = round(pooled[name][k], 3)                             # WHAT: metric over all pixels together | WHY: large-coral images weigh more here
    rows.append(row)                                                                   # WHAT: add the finished row | WHY: build the table
print("Table A: test metrics (473 images); per-image mean ± std, median, and pooled over all pixels")   # WHAT: table title | WHY: explains the three ways of aggregating
display(pd.DataFrame(rows).set_index("metric"))                                        # WHAT: show Table A | WHY: the full results table

cov = res["coverage_mae_pct_points"]                                                   # WHAT: mean absolute error of the coverage estimate per image | WHY: what the app's main number is worth
print("Table B: coverage error (|predicted % - true %| per image, mean)")             # WHAT: table title | WHY: explains the metric
display(pd.DataFrame([{"method": "Otsu baseline", "coverage error (pp)": round(cov["baseline"], 2)},   # WHAT: baseline coverage error | WHY: classical reference
                      {"method": "U-Net (scratch)", "coverage error (pp)": round(cov["unet"], 2)},     # WHAT: standard U-Net coverage error | WHY: second model
                      {"method": "ResNet34-U-Net (final)", "coverage error (pp)": round(cov["resnet34_unet"], 2)}]).set_index("method"))  # WHAT: final model coverage error | WHY: 3.4 points on average

print("Table C: per-image mean IoU on each unseen test site")                         # WHAT: table title | WHY: generalisation to new locations
display(pd.DataFrame([{"site": p["site"], "images": p["n_images"], "true coral %": round(p["gt_coverage_mean_pct"], 1),   # WHAT: site name, image count, average coral share | WHY: context for each site
                       "Otsu IoU": round(p["baseline_iou"], 3), "U-Net IoU": round(p["unet_iou"], 3),             # WHAT: baseline and U-Net IoU on that site | WHY: compare per site
                       "ResNet34 IoU": round(p["resnet34_unet_iou"], 3)} for p in res["per_site"]]).set_index("site"))  # WHAT: final model IoU on that site | WHY: it wins at every site

per_img = pd.read_csv(ROOT / "reports" / "test_per_image_resnet34_unet.csv")          # WHAT: load the final model's per-image results | WHY: individual images, as the project asks
coral = per_img[per_img["gt_coverage"] > 0.02].sort_values("iou")                      # WHAT: keep images with more than 2% coral, sorted by IoU | WHY: avoids empty images where IoU is trivially 0 or 1
pick = coral.iloc[[len(coral) - 1, len(coral) * 3 // 4, len(coral) // 2, len(coral) // 4, 5]]   # WHAT: best, upper-quartile, median, lower-quartile and a poor image | WHY: a spread of cases
tab = pick[["stem", "tp", "fp", "fn", "tn", "iou", "dice"]].copy()                     # WHAT: keep the counts and the two overlap scores | WHY: show how each score comes from the counts
tab["2·IoU/(1+IoU)"] = 2 * tab["iou"] / (1 + tab["iou"])                               # WHAT: compute Dice from IoU with the formula | WHY: must equal the Dice column
tab["Dice ≥ IoU"] = tab["dice"] >= tab["iou"]                                          # WHAT: check Dice is not below IoU | WHY: the project asks us to verify it per image
tab["Dice − IoU"] = tab["dice"] - tab["iou"]                                           # WHAT: the gap between the two scores | WHY: largest at medium overlap, small near 0 and 1
print("Table D: individual test images (final model)")                                 # WHAT: table title | WHY: per-image check of the identity
display(tab.set_index("stem").round(3))                                                # WHAT: show Table D rounded to 3 decimals | WHY: readable
gap = per_img["dice"] - per_img["iou"]                                                 # WHAT: Dice − IoU for all 473 images | WHY: find where the gap is largest
print(f"largest Dice−IoU gap on the test set: {gap.max():.3f} at IoU {per_img.loc[gap.idxmax(), 'iou']:.3f} "   # WHAT: print the largest gap and the IoU where it occurs | WHY: answers 'when is the gap larger'?
      f"(theory: maximum 0.172 at IoU = √2 − 1 ≈ 0.414)")                              # WHAT: print the theoretical maximum | WHY: our data matches the theory
'''
