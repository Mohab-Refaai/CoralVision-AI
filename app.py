"""CoralVision AI - Gradio app: segment visible coral in an underwater photo and measure coverage.

Run locally:   .venv\\Scripts\\python app.py          (http://127.0.0.1:7860)
Hugging Face Spaces runs this file directly (CPU, or GPU when the Space has one).
The model is only loaded, never trained, at startup.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry
import gradio as gr  # noqa: E402
import numpy as np

from src.inference.app_logic import UploadError, analyse, load_upload, mask_to_png, render_overlay, stats_html
from src.utils import load_config, resolve, setup_logging

setup_logging()
log = logging.getLogger("app")
CFG = load_config()
CKPT = resolve(os.environ.get("CORALVISION_CHECKPOINT", CFG["app"]["checkpoint"]))
SAMPLES = sorted(resolve("data/samples").glob("*.jpg"))
PP = CFG["postprocess"]

_predictor = None
_load_error: str | None = None
try:
    from src.inference.predictor import CoralPredictor

    _predictor = CoralPredictor(CKPT, device=os.environ.get("CORALVISION_DEVICE") or None)  # cpu/cuda override
    log.info("model loaded from %s on %s", CKPT, _predictor.device)
    # validation-tuned defaults stored with the selected model (scripts/evaluate.py)
    PP = {**PP, **{k: v for k, v in (("threshold", _predictor.selection.get("threshold")),
                                      ("morphology", _predictor.selection.get("morphology"))) if v is not None}}
except Exception as e:  # noqa: BLE001 - the UI must still start and explain the problem
    _load_error = f"The model checkpoint could not be loaded from `{CKPT}` ({type(e).__name__}: {e}). See README, section 'Model weights'."
    log.error(_load_error)

LEGEND = ("<div class='cv-legend' role='list' aria-label='Overlay legend'>"
          "<span role='listitem'><i style='background:#ff5c8d'></i>Coral (segmented)</span>"
          "<span role='listitem'><i style='background:#7a8a91'></i>Background: everything else, left unchanged</span></div>")
_sel = _predictor.selection if _predictor else {}
_ARCH_LABEL = {"unet": "U-Net trained from scratch", "resnet34_unet": "U-Net with ResNet34 encoder (ImageNet pre-trained)"}
_arch = _sel.get("arch", "unet")
_tuning = (f"Default threshold {PP['threshold']:.2f} and clean-up '{PP['morphology']}' were tuned on the validation split."
           if _sel.get("threshold") is not None else f"Default threshold {PP['threshold']:.2f} (config default).")
MODEL_INFO = (f"Model: **{_ARCH_LABEL.get(_arch, _arch)}**. {_tuning} "
              f"Running on {_predictor.device.type.upper() if _predictor else 'n/a'}.")
DISCLAIMER = ("CoralVision measures how much of the photo shows **visible coral**. It does not assess coral health, "
              "bleaching or species, and it is not a substitute for a reef survey by trained scientists.")


def run(file_path: str | None, threshold: float, opacity: float, morph: str, kernel: int, min_region: int):
    """Upload -> validate -> predict -> post-process -> outputs. Errors become a visible message."""
    empty = (None, None, None, "", None, None, None)
    if _predictor is None:
        return (*empty[:-1], f"**Model unavailable.** {_load_error}")
    if not file_path:
        return (*empty[:-1], "Upload a JPG or PNG underwater photo, or pick one of the samples.")
    try:
        rgb = load_upload(file_path, CFG["app"]["max_upload_mb"])
    except UploadError as e:
        return (*empty[:-1], f"**Upload rejected.** {e}")
    t0 = time.perf_counter()
    prob = _predictor.predict_proba(rgb)
    infer_ms = (time.perf_counter() - t0) * 1000
    state = {"rgb": rgb, "prob": prob, "ms": infer_ms, "name": Path(file_path).stem}
    return (*render(state, threshold, opacity, morph, kernel, min_region), state, "")


def render(state: dict | None, threshold: float, opacity: float, morph: str, kernel: int, min_region: int):
    """Re-apply post-processing settings without re-running the network."""
    if not state:
        return None, None, None, "", None
    a = analyse(state["prob"], state["ms"], threshold, morph, int(kernel), int(min_region))
    rgb = state["rgb"]
    h, w = rgb.shape[:2]
    return (rgb, render_overlay(rgb, a.mask, opacity), (a.mask * 255).astype(np.uint8),
            stats_html(a, h, w, _predictor.device.type), mask_to_png(a.mask, state["name"] + "_coral_mask"))


def rerender(state, threshold, opacity, morph, kernel, min_region):
    return render(state, threshold, opacity, morph, kernel, min_region)


CSS = """
:root { --cv-abyss:#0b3954; --cv-reef:#ff5c8d; --cv-shallow:#e9f3f6; --cv-kelp:#1f6f6b; --cv-ink:#0f2733; }
.gradio-container { background: linear-gradient(180deg, #d8ebf1 0%, var(--cv-shallow) 260px) !important; }
#cv-head { background: var(--cv-abyss); color: #f2f8fa; border-radius: 14px; padding: 22px 26px 18px; }
#cv-head h1 { font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif; font-size: 2.1rem; font-weight: 700;
  letter-spacing: -0.01em; margin: 0 0 4px; color: #f2f8fa; }
#cv-head p { margin: 0; max-width: 72ch; color: #c5dde6; font-size: 0.98rem; }
#cv-disclaimer { border-left: 4px solid var(--cv-reef); background: #fff; padding: 10px 14px; border-radius: 6px; }
#cv-disclaimer, #cv-disclaimer * { color: var(--cv-ink) !important; }
.cv-readout { color: var(--cv-ink); }
.cv-gauge { height: 18px; border-radius: 9px; background: #cfe3ea; overflow: hidden; }
.cv-gauge-fill { height: 100%; background: var(--cv-reef); border-radius: 9px 0 0 9px; }
.cv-cover { margin: 10px 0 6px; font-size: 1rem; }
.cv-cover-num { font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif; font-size: 2.4rem; font-weight: 700;
  color: var(--cv-abyss); margin-right: 6px; font-variant-numeric: tabular-nums; }
.cv-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.cv-table th { text-align: left; font-weight: 500; color: #4a6672; padding: 5px 0; }
.cv-table td { text-align: right; padding: 5px 0; }
.cv-table, .cv-table tr, .cv-table th, .cv-table td { border: none !important; background: transparent !important; }
.cv-table tr + tr th, .cv-table tr + tr td { border-top: 1px solid #d5e4ea !important; }
.cv-table th, .cv-table td { padding: 6px 0 !important; font-size: 0.95rem; }
.cv-note { font-size: 0.85rem; color: #4a6672; margin-top: 8px; }
#cv-status:empty { display: none; }
.cv-legend { display: flex; gap: 22px; flex-wrap: wrap; color: var(--cv-ink); font-size: 0.95rem; padding: 2px 4px; }
.cv-legend i { display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 7px; vertical-align: -2px; }
#cv-model, #cv-model * { color: #4a6672 !important; font-size: 0.9rem; }
#cv-run { background: var(--cv-kelp) !important; color: #fff !important; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Atkinson Hyperlegible"), "Segoe UI", "sans-serif"],
)
HEAD = ('<script>(function(){var u=new URL(window.location);if(u.searchParams.get("__theme")!=="light"){u.searchParams.set("__theme","light");window.location.replace(u.toString());}})();</script>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&display=swap">')

with gr.Blocks(title="CoralVision AI", analytics_enabled=False) as demo:
    gr.HTML("<div id='cv-head'><h1>CoralVision AI</h1>"
            "<p>Upload an underwater reef photo. A U-Net trained on the CoralscapesV2 Red Sea dataset marks every "
            "pixel of visible coral and measures how much of the frame it covers.</p></div>")
    gr.Markdown(DISCLAIMER, elem_id="cv-disclaimer")
    state = gr.State(None)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=300):
            upload = gr.File(label="Underwater photo (JPG or PNG, up to "
                                   f"{CFG['app']['max_upload_mb']} MB)", file_types=[".jpg", ".jpeg", ".png"],
                             type="filepath")
            run_btn = gr.Button("Analyse coral coverage", variant="primary", elem_id="cv-run")
            status = gr.Markdown("", elem_id="cv-status")
            if SAMPLES:
                gr.Examples([[str(p)] for p in SAMPLES], inputs=[upload], label="Or try a sample from the test set",
                            example_labels=[p.stem.replace("_", " ") for p in SAMPLES])
            with gr.Accordion("Segmentation settings", open=True):
                threshold = gr.Slider(0.05, 0.95, value=PP["threshold"], step=0.05, label="Coral probability threshold",
                                      info="Lower finds more coral (and more false alarms).")
                opacity = gr.Slider(0, 1, value=0.5, step=0.05, label="Overlay opacity")
                morph = gr.Dropdown(["none", "open", "close", "open_close"], value=PP["morphology"],
                                    label="Mask clean-up", info="Open removes specks; close fills small holes.")
                kernel = gr.Slider(3, 21, value=PP["kernel_size"], step=2, label="Clean-up kernel size (px)")
                min_region = gr.Number(value=PP["min_region_px"], precision=0, minimum=0,
                                       label="Ignore coral regions smaller than (px)")
        with gr.Column(scale=8):
            with gr.Row():
                original_img = gr.Image(label="Original photo", interactive=False, height=300)
                overlay_img = gr.Image(label="Coral overlay", interactive=False, height=300)
            gr.HTML(LEGEND)
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    mask_img = gr.Image(label="Binary coral mask (white = coral, black = background)",
                                        interactive=False, height=250, image_mode="L")
                with gr.Column(scale=4, min_width=280):
                    readout = gr.HTML()
                    download = gr.File(label="Download coral mask (PNG, original size, coral = white)")
            gr.Markdown(MODEL_INFO, elem_id="cv-model")
    if _load_error:
        gr.Markdown(f"**Model unavailable.** {_load_error}")
    gr.Markdown("Dataset: CoralscapesV2 (Sauder et al., ECCV 2026 Workshop on Marine Vision), Apache-2.0. "
                "Sample images are from its test split.", elem_id="cv-foot")

    outs = [original_img, overlay_img, mask_img, readout, download]
    settings = [threshold, opacity, morph, kernel, min_region]
    run_btn.click(run, [upload, *settings], [*outs, state, status])
    upload.upload(run, [upload, *settings], [*outs, state, status])
    for comp in settings:
        comp.release(rerender, [state, *settings], outs) if isinstance(comp, gr.Slider) else \
            comp.change(rerender, [state, *settings], outs)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, max_file_size=f"{CFG['app']['max_upload_mb']}mb",
                server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
