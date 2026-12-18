"""Training loop: Adam, bf16 autocast, ReduceLROnPlateau, early stopping, best checkpoint, history."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import batch_confusions, metrics_from_confusion

log = logging.getLogger(__name__)


def gpu_temperature() -> int | None:
    """Current GPU temperature in C via nvidia-smi (None if unavailable)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 - monitoring must never crash training
        return None


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device,
                    amp_dtype: torch.dtype | None, threshold: float = 0.5, ignore_index: int = 255) -> dict[str, float]:
    """Mean loss and per-image-averaged IoU / Dice (at network resolution)."""
    model.eval()
    losses, ious, dices = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        losses.append(float(loss_fn(logits, y)) * x.shape[0])
        for c in batch_confusions(logits, y, threshold, ignore_index):
            m = metrics_from_confusion(c)
            ious.append(m["iou"])
            dices.append(m["dice"])
    n = len(ious)
    return {"loss": sum(losses) / n, "iou": float(np.mean(ious)), "dice": float(np.mean(dices))}


def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, loss_fn: nn.Module,
          cfg: dict[str, Any], out_dir: Path, device: torch.device, run_meta: dict[str, Any]) -> dict[str, Any]:
    """Run training; writes best.pt, last.pt and history.json to ``out_dir``. Returns the summary."""
    tc = cfg["train"]
    ign = cfg["binary_task"]["ignore_index"]
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "none": None}[tc["amp_dtype"]]
    if device.type != "cuda":
        amp_dtype = None
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sc = tc["scheduler"]
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=sc["factor"],
                                                       patience=sc["patience"], min_lr=sc["min_lr"])
    history: list[dict[str, Any]] = []
    best, best_epoch, bad = -1.0, -1, 0
    t_start = time.time()
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0 = time.time()
        run_loss, n_seen = 0.0, 0
        for step, (x, y, _) in enumerate(train_loader):
            if step % 50 == 0:
                temp = gpu_temperature()
                while temp is not None and temp >= tc["max_gpu_temp_c"]:
                    log.warning("GPU %d C >= %d C, pausing 30 s", temp, tc["max_gpu_temp_c"])
                    time.sleep(30)
                    temp = gpu_temperature()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            run_loss += loss.detach().item() * x.shape[0]
            n_seen += x.shape[0]
        train_time = time.time() - t0
        val = evaluate_loader(model, val_loader, loss_fn, device, amp_dtype, ignore_index=ign)
        lr = opt.param_groups[0]["lr"]
        rec = {"epoch": epoch, "train_loss": run_loss / n_seen, "val_loss": val["loss"], "val_iou": val["iou"],
               "val_dice": val["dice"], "lr": lr, "epoch_time_s": round(time.time() - t0, 2),
               "train_time_s": round(train_time, 2), "gpu_temp_c": gpu_temperature()}
        history.append(rec)
        sched.step(val["iou"])
        improved = val["iou"] > best
        if improved:
            best, best_epoch, bad = val["iou"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_iou": best, "config": cfg,
                        "norm": run_meta["norm"], "meta": run_meta}, out_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "config": cfg,
                    "meta": run_meta}, out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        log.info("epoch %d | train %.4f | val loss %.4f IoU %.4f Dice %.4f | lr %.1e | %.0fs%s",
                 epoch, rec["train_loss"], val["loss"], val["iou"], val["dice"], lr, rec["epoch_time_s"],
                 " *" if improved else "")
        if bad >= tc["early_stopping_patience"]:
            log.info("early stopping at epoch %d (best %d, val IoU %.4f)", epoch, best_epoch, best)
            break
    summary = {"best_epoch": best_epoch, "best_val_iou": best, "epochs_run": len(history),
               "total_time_s": round(time.time() - t_start, 1),
               "best_val_dice": history[best_epoch - 1]["val_dice"] if best_epoch > 0 else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
