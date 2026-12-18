"""Phases 6-7: model selection on VALIDATION, then one-shot TEST evaluation.

Order of operations (the test set is never used for any choice):
 1. Loss comparison (standard U-Net, BCE vs BCE+Dice): best validation IoU from training history.
 2. Architecture candidates: standard U-Net (best loss) and ResNet34-U-Net (same loss).
    For each, on VALIDATION at original resolution: threshold sweep 0.10-0.90, then the
    post-processing option (none/open/close/open_close) at the tuned threshold.
 3. Final model = highest validation IoU; if the two are within 0.01 IoU, the smaller/faster model
    wins (DEC-009, fixed before test evaluation). Exported to checkpoints/best_model.pt.
 4. Efficiency: parameters, weight file size, GPU and CPU latency, peak GPU memory.
 5. TEST: both architectures (at their validation-tuned settings) + the Otsu baseline, identical
    images and metric code; per-image, mean, pooled, per-site; figures; reports/evaluation.md.

    python scripts/evaluate.py
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import viz  # noqa: E402
from src.baseline.classical import OtsuBaseline  # noqa: E402
from src.data.class_mapping import build_binary_lut  # noqa: E402
from src.data.parquet_source import iter_split, load_stems  # noqa: E402
from src.evaluation.metrics import METRIC_NAMES, Confusion, confusion, metrics_from_confusion, summarize  # noqa: E402
from src.evaluation.runner import evaluate_split  # noqa: E402
from src.inference.predictor import CoralPredictor  # noqa: E402
from src.models.unet import count_parameters  # noqa: E402
from src.postprocessing.postprocess import binarize, morphology  # noqa: E402
from src.utils import load_config, resolve, setup_logging  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("evaluate")
LOSS_RUNS = {"bce": "BCEWithLogits", "bce_dice": "BCEWithLogits + Dice"}
ARCH_NAMES = {"unet": "Standard U-Net (scratch)", "resnet34_unet": "ResNet34-U-Net (ImageNet)"}
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)
MORPH = ["none", "open", "close", "open_close"]


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_curves(hists: dict[str, list[dict]], names: dict[str, str], colors: dict[str, str], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    panels = [("loss", "Loss (train solid, val dashed)"), ("val_iou", "Validation IoU"),
              ("val_dice", "Validation Dice"), ("lr", "Learning rate")]
    for ax, (key, title) in zip(axes.flat, panels):
        for k, (run, h) in enumerate(hists.items()):
            ep = [r["epoch"] for r in h]
            c = colors[run]
            if key == "loss":
                ax.plot(ep, [r["train_loss"] for r in h], color=c, label=f"{names[run]} train")
                ax.plot(ep, [r["val_loss"] for r in h], color=c, linestyle="--", label=f"{names[run]} val")
            else:
                ax.plot(ep, [r[key] for r in h], color=c, label=names[run])
                if key == "val_iou":
                    b = max(h, key=lambda r: r["val_iou"])
                    ax.scatter([b["epoch"]], [b["val_iou"]], color=c, s=60, zorder=3, edgecolor="white", linewidth=2)
                    ax.annotate(f"best {b['val_iou']:.3f} @ {b['epoch']}", (b["epoch"], b["val_iou"]),
                                textcoords="offset points", xytext=(4, -14 if k == 0 else 6), fontsize=8, color=viz.TEXT2)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        if key == "loss":  # clip rare early spikes (e.g. epoch-1 BN adaptation) so trends stay readable
            vals = [r[k2] for h in hists.values() for r in h for k2 in ("train_loss", "val_loss")]
            top = float(np.percentile(vals, 97)) * 1.15
            if max(vals) > top:
                ax.set_ylim(0, top)
                ax.text(0.98, 0.95, f"y-axis clipped; max {max(vals):.1f}", transform=ax.transAxes, ha="right",
                        va="top", fontsize=7, color=viz.TEXT2)
        if key == "lr":
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=8)
    viz.save(fig, path)


def validation_sweep(pred: CoralPredictor, cfg: dict, lut: np.ndarray, ign: int) -> dict:
    """Per-image mean IoU/Dice on validation for every threshold, then for each morphology at the best one."""
    per_t = {t: [] for t in THRESHOLDS}
    probs_gt = []
    for s in iter_split(resolve(cfg["dataset"]["root"]), "validation"):
        gt = lut[s.label]
        prob = pred.predict_proba(s.image)
        for t in THRESHOLDS:
            per_t[t].append(metrics_from_confusion(confusion(prob >= t, gt, ign)))
        # keep a half-resolution copy for the morphology check (memory)
        probs_gt.append((cv2.resize(prob, (gt.shape[1] // 2, gt.shape[0] // 2), interpolation=cv2.INTER_AREA),
                         cv2.resize(gt, (gt.shape[1] // 2, gt.shape[0] // 2), interpolation=cv2.INTER_NEAREST)))
    curve = {float(t): {m: float(np.mean([x[m] for x in v])) for m in ("iou", "dice", "precision", "recall")}
             for t, v in per_t.items()}
    best_t = max(curve, key=lambda t: curve[t]["iou"])
    morph = {}
    k = max(3, cfg["postprocess"]["kernel_size"] // 2 * 2 - 1)  # half resolution -> roughly half kernel
    for op in MORPH:
        ious = [metrics_from_confusion(confusion(morphology(binarize(p, best_t), op, k), g, ign))["iou"] for p, g in probs_gt]
        morph[op] = float(np.mean(ious))
    best_op = max(MORPH, key=lambda o: (round(morph[o], 4), o == "none"))
    if morph[best_op] - morph["none"] < 0.002:
        best_op = "none"  # keep it simple unless clean-up clearly helps
    return {"curve": curve, "best_threshold": best_t, "val_iou_at_0.5": curve[0.5]["iou"],
            "val_iou_tuned": curve[best_t]["iou"], "val_dice_tuned": curve[best_t]["dice"],
            "morphology_val_iou_half_res": morph, "best_morphology": best_op}


def make_post(pred: CoralPredictor, t: float, op: str, kernel: int):
    return lambda rgb: morphology(binarize(pred.predict_proba(rgb), t), op, kernel)


def cpu_latency(ckpt: Path, images: list[np.ndarray]) -> float:
    p = CoralPredictor(ckpt, device="cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    p.predict_proba(images[0])  # warm-up
    ts = []
    for im in images:
        t0 = time.perf_counter()
        p.predict_proba(im)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def peak_gpu_mb(pred: CoralPredictor, img: np.ndarray) -> float | None:
    if pred.device.type != "cuda":
        return None
    torch.cuda.reset_peak_memory_stats()
    pred.predict_proba(img)
    return torch.cuda.max_memory_allocated() / 2 ** 20


def overlay(img: np.ndarray, mask: np.ndarray, color=(255, 92, 141), alpha: float = 0.5) -> np.ndarray:
    out = img.copy()
    m = mask == 1
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return out


def error_map(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """TP aqua, FP orange, FN violet, TN dark grey, ignored light grey."""
    e = np.full((*gt.shape, 3), 45, np.uint8)
    e[(gt == 1) & (pred == 1)] = viz.TP_RGB
    e[(gt == 0) & (pred == 1)] = viz.FP_RGB
    e[(gt == 1) & (pred == 0)] = viz.FN_RGB
    e[gt == 255] = (200, 200, 200)
    return e


def small(a: np.ndarray, w: int = 1024) -> np.ndarray:
    h = int(a.shape[0] * w / a.shape[1])
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if a.ndim == 3 else cv2.INTER_NEAREST)


def main() -> int:
    setup_logging()
    cfg = load_config()
    viz.apply_style()
    figs, rep = resolve("reports/figures"), resolve("reports")
    ck = resolve(cfg["train"]["checkpoint_dir"])
    ign = cfg["binary_task"]["ignore_index"]
    lut = build_binary_lut(cfg["binary_task"]["coral_states"], ignore_index=ign)
    kernel = cfg["postprocess"]["kernel_size"]

    # ---------- 1. loss comparison (validation, standard U-Net) ----------
    loss_hist = {r: json.loads((ck / r / "history.json").read_text()) for r in LOSS_RUNS}
    loss_sum = {r: json.loads((ck / r / "summary.json").read_text()) for r in LOSS_RUNS}
    plot_curves(loss_hist, LOSS_RUNS, {"bce": viz.BLUE, "bce_dice": viz.ORANGE}, figs / "training_curves.png")
    best_loss = max(LOSS_RUNS, key=lambda r: loss_sum[r]["best_val_iou"])
    log.info("loss comparison: %s", {r: round(loss_sum[r]["best_val_iou"], 4) for r in LOSS_RUNS})

    # ---------- 2. architecture candidates ----------
    cands = {"unet": ck / best_loss / "best.pt", "resnet34_unet": ck / "resnet34_unet" / "best.pt"}
    arch_hist = {"unet": loss_hist[best_loss], "resnet34_unet": json.loads((ck / "resnet34_unet" / "history.json").read_text())}
    arch_sum = {"unet": loss_sum[best_loss], "resnet34_unet": json.loads((ck / "resnet34_unet" / "summary.json").read_text())}
    plot_curves(arch_hist, ARCH_NAMES, {"unet": viz.BLUE, "resnet34_unet": viz.AQUA}, figs / "training_curves_architectures.png")
    preds = {a: CoralPredictor(p) for a, p in cands.items()}
    sweeps = {}
    for a, p in preds.items():
        log.info("validation sweep: %s", a)
        sweeps[a] = validation_sweep(p, cfg, lut, ign)
        log.info("%s: best threshold %.2f val IoU %.4f (0.5: %.4f), morphology %s", a, sweeps[a]["best_threshold"],
                 sweeps[a]["val_iou_tuned"], sweeps[a]["val_iou_at_0.5"], sweeps[a]["best_morphology"])

    # threshold curves figure
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for a, c in (("unet", viz.BLUE), ("resnet34_unet", viz.AQUA)):
        cv = sweeps[a]["curve"]
        ax.plot(list(cv), [v["iou"] for v in cv.values()], color=c, label=ARCH_NAMES[a])
        bt = sweeps[a]["best_threshold"]
        ax.scatter([bt], [cv[bt]["iou"]], color=c, s=60, zorder=3, edgecolor="white", linewidth=2)
    ax.set_xlabel("probability threshold"); ax.set_ylabel("validation IoU (per-image mean)")
    ax.set_title("Threshold tuning on validation only"); ax.legend(fontsize=8)
    viz.save(fig, figs / "threshold_tuning_validation.png")

    # ---------- 3. efficiency ----------
    sample_imgs = [s.image for s, _ in zip(iter_split(resolve(cfg["dataset"]["root"]), "test", decode_label=False), range(6))]
    eff = {}
    for a, p in preds.items():
        sd_bytes = sum(t.numel() * t.element_size() for t in p.model.state_dict().values())
        eff[a] = {"params": count_parameters(p.model), "weights_mb_fp32": sd_bytes / 2 ** 20,
                  "peak_gpu_mb_inference": peak_gpu_mb(p, sample_imgs[0]),
                  "cpu_latency_ms_median": cpu_latency(cands[a], sample_imgs[:5]),
                  "train_time_min": arch_sum[a]["total_time_s"] / 60, "epochs_run": arch_sum[a]["epochs_run"],
                  "best_epoch": arch_sum[a]["best_epoch"]}
        log.info("efficiency %s: %s", a, eff[a])

    # ---------- 4. selection rule (validation + efficiency only) ----------
    va, vb = sweeps["unet"]["val_iou_tuned"], sweeps["resnet34_unet"]["val_iou_tuned"]
    if abs(va - vb) < 0.01:
        final = min(preds, key=lambda a: eff[a]["cpu_latency_ms_median"])
        reason = f"validation IoU within 0.01 ({va:.4f} vs {vb:.4f}); faster CPU inference decides"
    else:
        final = "unet" if va > vb else "resnet34_unet"
        reason = f"higher validation IoU at tuned threshold ({max(va, vb):.4f} vs {min(va, vb):.4f})"
    log.info("FINAL MODEL: %s (%s)", final, reason)
    fck = torch.load(cands[final], map_location="cpu", weights_only=False)
    fck["config"]["postprocess"]["threshold"] = sweeps[final]["best_threshold"]
    fck["config"]["postprocess"]["morphology"] = sweeps[final]["best_morphology"]
    torch.save({k: fck[k] for k in ("model", "config", "norm", "epoch", "val_iou", "meta")}
               | {"selection": {"arch": final, "reason": reason, "threshold": sweeps[final]["best_threshold"],
                                "morphology": sweeps[final]["best_morphology"]}}, ck / "best_model.pt")

    # ---------- 5. test evaluation (once, settings fixed above) ----------
    data_root = resolve(cfg["dataset"]["root"])
    test = {}
    for a, p in preds.items():
        t, op = sweeps[a]["best_threshold"], sweeps[a]["best_morphology"]
        log.info("test evaluation: %s (threshold %.2f, %s)", a, t, op)
        res = evaluate_split(make_post(p, t, op, kernel), data_root, "test", cfg)
        write_csv(res["per_image"], rep / f"test_per_image_{a}.csv")
        test[a] = res
    base = json.loads((rep / "baseline" / "test_summary.json").read_text())
    base_rows = list(csv.DictReader(open(rep / "baseline" / "test_per_image.csv")))
    for r in base_rows:
        for k in (*METRIC_NAMES, "gt_coverage", "pred_coverage_labelled"):
            r[k] = float(r[k])

    rows = test[final]["per_image"]
    tot: Confusion = test[final]["total"]
    sums = {a: summarize(test[a]["per_image"]) for a in test}
    pooled = {a: metrics_from_confusion(test[a]["total"]) for a in test}
    identity_ok = all(abs(r["dice"] - 2 * r["iou"] / (1 + r["iou"])) < 1e-9 and r["dice"] >= r["iou"] - 1e-12
                      for a in test for r in test[a]["per_image"])
    n_valid = tot.tp + tot.fp + tot.fn + tot.tn
    all_bg_pooled = (tot.tn + tot.fp) / n_valid
    all_bg_img = float(np.mean([(r["tn"] + r["fp"]) / max(r["tp"] + r["fp"] + r["fn"] + r["tn"], 1) for r in rows]))
    gt_cov = np.array([r["gt_coverage"] for r in rows]) * 100
    cov = {a: np.array([r["pred_coverage_labelled"] for r in test[a]["per_image"]]) * 100 for a in test}
    cov["baseline"] = np.array([r["pred_coverage_labelled"] for r in base_rows]) * 100
    cov_mae = {k: float(np.abs(v - gt_cov).mean()) for k, v in cov.items()}
    gpu_lat = {a: float(np.median([r["latency_ms"] for r in test[a]["per_image"]])) for a in test}

    # per-site generalisation (test sites are unseen in training)
    sites = sorted({r["site"] for r in rows}, key=lambda s: int(s[4:]))
    per_site = []
    for sname in sites:
        rec = {"site": sname, "n_images": sum(r["site"] == sname for r in rows),
               "gt_coverage_mean_pct": float(np.mean([r["gt_coverage"] for r in rows if r["site"] == sname]) * 100),
               "baseline_iou": float(np.mean([r["iou"] for r in base_rows if r["site"] == sname]))}
        for a in test:
            sr = [r for r in test[a]["per_image"] if r["site"] == sname]
            rec[f"{a}_iou"] = float(np.mean([r["iou"] for r in sr]))
            rec[f"{a}_dice"] = float(np.mean([r["dice"] for r in sr]))
        per_site.append(rec)

    out = {"loss_comparison_validation": {r: loss_sum[r] for r in LOSS_RUNS}, "selected_loss": best_loss,
           "validation_tuning": sweeps, "efficiency": eff, "final_model": final, "selection_reason": reason,
           "n_test_images": len(rows),
           "test_per_image": {a: sums[a] for a in test}, "test_pooled": pooled,
           "test_pooled_confusion": {a: test[a]["total"].as_dict() for a in test},
           "baseline": {"method": base["method"], "per_image": base["per_image_mean"], "pooled": base["pooled_metrics"]},
           "dice_iou_identity_holds_every_image": identity_ok,
           "all_background_accuracy": {"pooled": all_bg_pooled, "per_image_mean": all_bg_img},
           "coverage_mae_pct_points": cov_mae,
           "coverage_pearson_r": {a: float(np.corrcoef(gt_cov, cov[a])[0, 1]) for a in test},
           "gpu_latency_ms_median_end_to_end": gpu_lat, "per_site": per_site}
    (rep / "test_results.json").write_text(json.dumps(out, indent=2))

    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(4.6, 4))
    cm = np.array([[tot.tn, tot.fp], [tot.fn, tot.tp]], dtype=np.float64)
    ax.imshow(cm / cm.sum(), cmap="Blues", vmin=0, vmax=cm.max() / cm.sum() * 1.15)
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{names[i][j]}\n{v / 1e6:.1f} M px\n{v / cm.sum() * 100:.1f}%", ha="center", va="center",
                    color="white" if v / cm.max() > 0.5 else viz.TEXT, fontsize=10)
    ax.set_xticks([0, 1], ["pred: not coral", "pred: coral"]); ax.set_yticks([0, 1], ["true: not coral", "true: coral"])
    ax.grid(False); ax.set_title(f"{ARCH_NAMES[final]}: test confusion (pooled)", fontsize=10)
    viz.save(fig, figs / "confusion_matrix.png")

    methods = [("Otsu baseline", base["per_image_mean"], viz.BASELINE), (ARCH_NAMES["unet"], sums["unet"], viz.BLUE),
               (ARCH_NAMES["resnet34_unet"], sums["resnet34_unet"], viz.AQUA)]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    x = np.arange(len(METRIC_NAMES)); wdt = 0.27
    for k, (lab, s, c) in enumerate(methods):
        vals = [s[m]["mean"] for m in METRIC_NAMES]
        bars = ax.bar(x + (k - 1) * wdt, vals, wdt - 0.03, color=c, label=lab)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=viz.TEXT2)
    ax.set_xticks(x, [m.capitalize() if m != "iou" else "IoU" for m in METRIC_NAMES]); ax.set_ylim(0, 1.1)
    ax.set_ylabel("per-image mean (test)"); ax.set_title("Test metrics on identical images")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.12), fontsize=8)
    viz.save(fig, figs / "metrics_baseline_vs_unet.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, m in zip(axes, ("iou", "dice")):
        ax.hist([[r[m] for r in base_rows], [r[m] for r in test["unet"]["per_image"]],
                 [r[m] for r in test["resnet34_unet"]["per_image"]]], bins=bins,
                color=[viz.BASELINE, viz.BLUE, viz.AQUA], label=["Otsu", "U-Net", "ResNet34-U-Net"])
        ax.set_title(f"Per-image {'IoU' if m == 'iou' else 'Dice'} on test (n={len(rows)})"); ax.set_xlabel(m)
    axes[0].set_ylabel("images"); axes[0].legend(fontsize=8)
    viz.save(fig, figs / "per_image_distributions.png")

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.scatter(gt_cov, cov["baseline"], s=9, color=viz.BASELINE, alpha=0.5, label=f"Otsu (MAE {cov_mae['baseline']:.1f} pp)")
    ax.scatter(gt_cov, cov[final], s=9, color=viz.BLUE if final == "unet" else viz.AQUA, alpha=0.7,
               label=f"{ARCH_NAMES[final]} (MAE {cov_mae[final]:.1f} pp)")
    ax.plot([0, 100], [0, 100], color=viz.TEXT2, linestyle="--", linewidth=1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(axis="both")
    ax.set_xlabel("true coral coverage per image (%)"); ax.set_ylabel("predicted coverage (%)")
    ax.set_title("Coverage estimation on test"); ax.legend(fontsize=7, loc="upper left")
    viz.save(fig, figs / "coverage_scatter.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    xs = np.arange(len(per_site)); wdt = 0.27
    for k, (key, lab, c) in enumerate((("baseline_iou", "Otsu", viz.BASELINE), ("unet_iou", "U-Net", viz.BLUE),
                                        ("resnet34_unet_iou", "ResNet34-U-Net", viz.AQUA))):
        ax.bar(xs + (k - 1) * wdt, [p[key] for p in per_site], wdt - 0.03, color=c, label=lab)
    ax.set_xticks(xs, [f"{p['site']}\n(n={p['n_images']}, coral {p['gt_coverage_mean_pct']:.0f}%)" for p in per_site], fontsize=8)
    ax.set_ylabel("per-image mean IoU"); ax.set_title("Generalisation to unseen test sites"); ax.legend(fontsize=8)
    viz.save(fig, figs / "per_site_iou.png")

    fp = preds[final]
    ft, fop = sweeps[final]["best_threshold"], sweeps[final]["best_morphology"]
    has = sorted([r for r in rows if r["gt_coverage"] >= 0.05], key=lambda r: r["iou"])
    picks = {"worst": has[0], "median": has[len(has) // 2], "best": has[-1]}
    samples = load_stems(data_root, "test", {r["stem"] for r in picks.values()})
    fig, axes = plt.subplots(3, 4, figsize=(16, 6.2))
    for row, (tag, r) in zip(axes, picks.items()):
        s = samples[r["stem"]]
        gt = lut[s.label]
        pm = make_post(fp, ft, fop, kernel)(s.image)
        for ax, (im, ttl) in zip(row, [(s.image, f"{tag}: {r['stem']}"), (overlay(s.image, (gt == 1).astype(np.uint8)), "ground truth"),
                                       (overlay(s.image, pm), f"prediction  IoU {r['iou']:.2f}  Dice {r['dice']:.2f}"),
                                       (error_map(gt, pm), "TP aqua / FP orange / FN violet")]):
            ax.imshow(small(im)); ax.set_title(ttl, fontsize=9, fontweight="normal"); ax.axis("off")
    viz.save(fig, figs / "qualitative_predictions.png")

    s = samples[picks["median"]["stem"]]
    feat, pol = base["method"].replace("Otsu on ", "").replace(")", "").split(" (")
    gt = lut[s.label]
    bm = OtsuBaseline(feat, pol == "inv", tuple(cfg["preprocess"]["cache_size"]))(s.image)
    fig, axes = plt.subplots(1, 3, figsize=(15, 2.9))
    for ax, (im, ttl) in zip(axes, [(overlay(s.image, (gt == 1).astype(np.uint8)), "ground truth"),
                                    (error_map(gt, bm), "Otsu baseline errors"),
                                    (error_map(gt, make_post(fp, ft, fop, kernel)(s.image)), f"{ARCH_NAMES[final]} errors")]):
        ax.imshow(small(im)); ax.set_title(ttl, fontsize=10, fontweight="normal"); ax.axis("off")
    viz.save(fig, figs / "baseline_vs_unet_example.png")

    # ---------- written report ----------
    A = ("unet", "resnet34_unet")
    md = ["# Evaluation report (generated by scripts/evaluate.py)", "",
          "All choices (loss, architecture, threshold, post-processing) were made on **validation** only. "
          "The test set was evaluated once, after those choices were fixed.", "",
          "## 1. Loss comparison: standard U-Net, validation", "",
          "| Loss | Best val IoU | Val Dice at best | Best epoch | Epochs | Time |", "|---|---|---|---|---|---|"]
    for r in LOSS_RUNS:
        sr = loss_sum[r]
        md.append(f"| {LOSS_RUNS[r]}{' **(selected)**' if r == best_loss else ''} | {sr['best_val_iou']:.4f} | "
                  f"{sr['best_val_dice']:.4f} | {sr['best_epoch']} | {sr['epochs_run']} | {sr['total_time_s'] / 60:.1f} min |")
    md += ["", "(Training-time validation metrics at 256x512 and threshold 0.5. One seed per loss.)", "",
           "## 2. Architecture comparison: same data, splits, augmentation, loss, optimiser, schedule and epoch budget", "",
           "| | " + " | ".join(ARCH_NAMES[a] for a in A) + " |", "|---|---|---|",
           f"| Encoder | random init, 4 x DoubleConv + max-pool | ResNet34 pre-trained on ImageNet-1k |",
           f"| Input normalisation | train-split mean/std | ImageNet mean/std (what the encoder was trained with) |",
           "| Parameters | " + " | ".join(f"{eff[a]['params']:,}" for a in A) + " |",
           "| Weights (fp32) | " + " | ".join(f"{eff[a]['weights_mb_fp32']:.1f} MB" for a in A) + " |",
           "| Training time | " + " | ".join(f"{eff[a]['train_time_min']:.0f} min ({eff[a]['epochs_run']} ep, best {eff[a]['best_epoch']})" for a in A) + " |",
           "| Val IoU at 0.5 | " + " | ".join(f"{sweeps[a]['val_iou_at_0.5']:.4f}" for a in A) + " |",
           "| Tuned threshold (val) | " + " | ".join(f"{sweeps[a]['best_threshold']:.2f}" for a in A) + " |",
           "| Val IoU at tuned threshold | " + " | ".join(f"{sweeps[a]['val_iou_tuned']:.4f}" for a in A) + " |",
           "| Post-processing chosen on val | " + " | ".join(sweeps[a]['best_morphology'] for a in A) + " |",
           "| GPU latency, median per image (RTX 2050, incl. resize) | " + " | ".join(f"{gpu_lat[a]:.0f} ms" for a in A) + " |",
           "| CPU latency, median per image | " + " | ".join(f"{eff[a]['cpu_latency_ms_median']:.0f} ms" for a in A) + " |",
           "| Peak GPU memory, inference | " + " | ".join(f"{eff[a]['peak_gpu_mb_inference']:.0f} MB" if eff[a]['peak_gpu_mb_inference'] else "n/a" for a in A) + " |",
           "", f"**Final model: {ARCH_NAMES[final]}**. Rule DEC-009: {reason}.", "",
           f"## 3. Test set ({len(rows)} images, 5 dive sites never seen in training)", "",
           "Per-image metrics at original resolution (1024x2048), unlabeled pixels excluded, then averaged (mean ± std). "
           "Empty-mask convention: if an image has no coral and none is predicted, IoU = Dice = 1.", "",
           "| Metric | Otsu baseline | " + " | ".join(ARCH_NAMES[a] for a in A) + f" | {ARCH_NAMES[final]} pooled |",
           "|---|---|---|---|---|"]
    for m in METRIC_NAMES:
        md.append(f"| {m} | {base['per_image_mean'][m]['mean']:.4f} | " +
                  " | ".join(f"{sums[a][m]['mean']:.4f} ± {sums[a][m]['std']:.3f}" for a in A) + f" | {pooled[final][m]:.4f} |")
    md += ["", f"Pooled confusion of the final model (pixels): TP {tot.tp:,} · FP {tot.fp:,} · FN {tot.fn:,} · TN {tot.tn:,}.", "",
           f"- **Dice/IoU check**: Dice = 2·IoU/(1+IoU) and Dice ≥ IoU hold for every test image of both models: **{identity_ok}**. "
           "The identity holds per image only. Means of the two do not satisfy it exactly, because the mapping is non-linear.",
           f"- **Why accuracy misleads**: a model that never predicts coral scores accuracy {all_bg_img:.4f} "
           f"(pooled {all_bg_pooled:.4f}) on these exact test labels. That is close to the final model's "
           f"{sums[final]['accuracy']['mean']:.4f}, even though the trivial model finds no coral at all (IoU 0 wherever coral exists). "
           "IoU and Dice ignore true negatives and therefore measure the minority class.",
           "- **Coverage MAE (percentage points per image)**: " + ", ".join(f"{k}: {v:.2f}" for k, v in cov_mae.items()) + ".",
           "", "## 4. Generalisation across unseen test sites (per-image mean IoU)", "",
           "| Site | Images | Mean true coral % | Otsu | U-Net | ResNet34-U-Net |", "|---|---|---|---|---|---|"]
    for p in per_site:
        md.append(f"| {p['site']} | {p['n_images']} | {p['gt_coverage_mean_pct']:.1f} | {p['baseline_iou']:.3f} | "
                  f"{p['unet_iou']:.3f} | {p['resnet34_unet_iou']:.3f} |")
    tr_cov = 24.68
    md += ["", "## 5. Class imbalance and loss choice", "",
           f"Coral makes up {tr_cov:.1f}% of labelled train pixels and about 14% of validation and test pixels: a ratio of roughly 1:3 to 1:6. "
           "That imbalance is moderate, not extreme. The Dice term already optimises overlap directly and does not depend on the class ratio, "
           "and threshold tuning on validation corrects remaining calibration bias. Weighted BCE and focal loss mainly help when "
           "positives are rare (a few percent of pixels) or when a large share of negatives are trivially easy. Here they would add "
           "two more 45-minute runs without a data-based reason to expect a gain, so they were not run (documented, not silently skipped).",
           "", "## Figures", "",
           "`figures/training_curves.png` (loss comparison), `figures/training_curves_architectures.png`, "
           "`figures/threshold_tuning_validation.png`, `figures/confusion_matrix.png`, `figures/metrics_baseline_vs_unet.png`, "
           "`figures/per_image_distributions.png`, `figures/coverage_scatter.png`, `figures/per_site_iou.png`, "
           "`figures/qualitative_predictions.png`, `figures/baseline_vs_unet_example.png`", ""]
    (rep / "evaluation.md").write_text("\n".join(md), encoding="utf-8")
    log.info("final=%s test IoU %.4f Dice %.4f", final, sums[final]["iou"]["mean"], sums[final]["dice"]["mean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
