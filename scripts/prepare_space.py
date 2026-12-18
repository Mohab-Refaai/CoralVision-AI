"""Assemble a self-contained Hugging Face Space folder in deploy/space/ (nothing is uploaded).

Copies only what inference needs: app.py, the inference-path modules of src/, config, samples,
the selected checkpoint (weights + config + normalisation + tuned settings) and requirements.
Test it locally on CPU:  cd deploy/space ; set CUDA_VISIBLE_DEVICES= ; python app.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "space"
SRC_FILES = ["src/__init__.py", "src/utils.py", "src/data/__init__.py", "src/data/class_mapping.py",
             "src/data/preprocessing.py", "src/models/__init__.py", "src/models/unet.py", "src/models/resnet_unet.py",
             "src/postprocessing/__init__.py", "src/postprocessing/postprocess.py", "src/inference/__init__.py",
             "src/inference/predictor.py", "src/inference/app_logic.py"]
HEADER = """---
title: CoralVision AI
emoji: 🪸
colorFrom: blue
colorTo: pink
sdk: gradio
sdk_version: 6.12.0
app_file: app.py
python_version: "3.11"
license: apache-2.0
---

"""


def main() -> int:
    ck = ROOT / "checkpoints" / "best_model.pt"
    if not ck.exists():
        print("checkpoints/best_model.pt missing - run scripts/evaluate.py first", file=sys.stderr)
        return 1
    if OUT.exists():
        shutil.rmtree(OUT)
    for rel in SRC_FILES + ["app.py", "configs/config.yaml", "checkpoints/best_model.pt"]:
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    shutil.copytree(ROOT / "data" / "samples", OUT / "data" / "samples")
    (OUT / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n")
    # Free Spaces run on CPU: install the CPU torch wheels (much smaller than the default CUDA build).
    req = (ROOT / "requirements-gradio.txt").read_text(encoding="utf-8")
    req = req.replace("torch==2.11.0", "torch==2.11.0+cpu").replace("torchvision==0.26.0", "torchvision==0.26.0+cpu")
    (OUT / "requirements.txt").write_text("--extra-index-url https://download.pytorch.org/whl/cpu\n" + req, encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (OUT / "README.md").write_text(HEADER + readme, encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 2 ** 20
    print(f"Space folder ready: {OUT} ({size:.1f} MB). Not uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
