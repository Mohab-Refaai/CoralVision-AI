"""Phase 6: train the U-Net.

    python scripts/train.py --loss bce        --run bce
    python scripts/train.py --loss bce_dice   --run bce_dice
    python scripts/train.py --loss bce --run smoke --limit 32 --epochs 2    # smoke test

Outputs to checkpoints/<run>/: best.pt, last.pt, history.json, summary.json, config.yaml, run_meta.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import CoralDataset, worker_init_fn  # noqa: E402
from src.models.unet import build_model, count_parameters  # noqa: E402
from src.training.losses import build_loss  # noqa: E402
from src.training.trainer import train  # noqa: E402
from src.utils import get_device, load_config, resolve, seed_everything, setup_logging  # noqa: E402

log = logging.getLogger("train")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["bce", "bce_dice", "dice"], required=True)
    ap.add_argument("--run", required=True, help="run name (folder under checkpoints/)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only N samples per split (smoke test)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arch", choices=["unet", "resnet34_unet"], default=None, help="overrides model.arch")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    if args.arch:
        cfg["model"]["arch"] = args.arch
    arch = cfg["model"].get("arch", "unet")
    if arch == "resnet34_unet":
        from src.models.resnet_unet import IMAGENET_MEAN, IMAGENET_STD
        cfg["model"]["normalization"] = "imagenet"   # pre-trained encoder expects ImageNet statistics
    norm = (IMAGENET_MEAN, IMAGENET_STD) if cfg["model"].get("normalization") == "imagenet" else None
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    seed = args.seed if args.seed is not None else cfg["project"]["seed"]
    cfg["project"]["seed"] = seed
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True

    proc = resolve(cfg["preprocess"]["processed_root"])
    tc = cfg["train"]
    train_ds = CoralDataset(cfg, "train", proc, train=True, limit=args.limit, norm=norm)
    val_ds = CoralDataset(cfg, "validation", proc, train=False, limit=args.limit, norm=norm)
    g = torch.Generator().manual_seed(seed)
    workers = tc["num_workers"]
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
              worker_init_fn=worker_init_fn if workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True, generator=g, **kw)
    val_loader = DataLoader(val_ds, batch_size=tc["batch_size"], shuffle=False, **kw)

    device = get_device()
    model = build_model(cfg).to(device)
    loss_fn = build_loss(args.loss, cfg["binary_task"]["ignore_index"], tc["dice_weight"])
    out = resolve(tc["checkpoint_dir"]) / args.run
    out.mkdir(parents=True, exist_ok=True)
    meta = {"run": args.run, "loss": args.loss, "arch": arch, "seed": seed, "n_train": len(train_ds), "n_val": len(val_ds),
            "params": count_parameters(model), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__, "python": platform.python_version(),
            "norm": {"mean": train_ds.mean, "std": train_ds.std,
                     "computed_on": "imagenet" if norm else "train"}}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("run %s: %s", args.run, meta)
    summary = train(model, train_loader, val_loader, loss_fn, cfg, out, device, meta)
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
