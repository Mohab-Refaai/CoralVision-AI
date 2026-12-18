"""CoralVision AI - Streamlit app (Streamlit Community Cloud entry point).

Same model, preprocessing, validation and post-processing code as app.py (Gradio); only the UI differs.
Run locally:  .venv\\Scripts\\streamlit run streamlit_app.py
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from src.inference.app_logic import UploadError, analyse, load_upload, render_overlay, stats_html
from src.utils import load_config, resolve

st.set_page_config(page_title="CoralVision AI", page_icon="🪸", layout="wide")

CFG = load_config()
CKPT = resolve(os.environ.get("CORALVISION_CHECKPOINT", CFG["app"]["checkpoint"]))
SAMPLES = {p.stem.replace("_", " "): p for p in sorted(resolve("data/samples").glob("*.jpg"))}
ARCH_LABEL = {"unet": "U-Net trained from scratch", "resnet34_unet": "U-Net with ResNet34 encoder (ImageNet pre-trained)"}

st.markdown("""
<style>
:root { --cv-abyss:#0b3954; --cv-reef:#ff5c8d; --cv-ink:#0f2733; }
.cv-head { background: var(--cv-abyss); color:#f2f8fa; border-radius:14px; padding:20px 24px 16px; margin-bottom:10px; }
.cv-head h1 { color:#f2f8fa; font-size:2.1rem; margin:0 0 4px; padding:0; }
.cv-head p { color:#c5dde6; margin:0; max-width:75ch; }
.cv-disclaimer { border-left:4px solid var(--cv-reef); background:#fff; color:var(--cv-ink); padding:10px 14px; border-radius:6px; margin-bottom:12px; }
.cv-legend { display:flex; gap:22px; flex-wrap:wrap; color:var(--cv-ink); font-size:0.95rem; margin:4px 0 10px; }
.cv-legend i { display:inline-block; width:14px; height:14px; border-radius:3px; margin-right:7px; vertical-align:-2px; }
.cv-readout { color:var(--cv-ink); }
.cv-gauge { height:18px; border-radius:9px; background:#cfe3ea; overflow:hidden; }
.cv-gauge-fill { height:100%; background:var(--cv-reef); }
.cv-cover { margin:10px 0 6px; }
.cv-cover-num { font-size:2.4rem; font-weight:700; color:var(--cv-abyss); margin-right:6px; }
.cv-table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
.cv-table th, .cv-table td { border:none !important; padding:6px 0; }
.cv-table th { text-align:left; font-weight:500; color:#4a6672; }
.cv-table td { text-align:right; }
.cv-table tr + tr th, .cv-table tr + tr td { border-top:1px solid #d5e4ea !important; }
.cv-note { font-size:0.85rem; color:#4a6672; }
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model ...")
def get_predictor():
    """Load the checkpoint once per server process (no training at start-up)."""
    from src.inference.predictor import CoralPredictor

    return CoralPredictor(CKPT, device=os.environ.get("CORALVISION_DEVICE") or None)


st.markdown("<div class='cv-head'><h1>CoralVision AI</h1><p>Upload an underwater reef photo. A U-Net trained on the "
            "CoralscapesV2 Red Sea dataset marks every pixel of visible coral and measures how much of the frame "
            "it covers.</p></div>", unsafe_allow_html=True)
st.markdown("<div class='cv-disclaimer'>CoralVision measures how much of the photo shows <b>visible coral</b>. It does "
            "not assess coral health, bleaching or species, and it is not a substitute for a reef survey by trained "
            "scientists.</div>", unsafe_allow_html=True)

try:
    predictor = get_predictor()
except Exception as e:  # noqa: BLE001 - explain instead of crashing
    st.error(f"The model checkpoint could not be loaded from `{CKPT}` ({type(e).__name__}: {e}).")
    st.stop()
sel = predictor.selection
pp = CFG["postprocess"]
default_t = float(sel.get("threshold", pp["threshold"]))
default_m = sel.get("morphology", pp["morphology"])

with st.sidebar:
    st.header("Image")
    upload = st.file_uploader(f"Underwater photo (JPG or PNG, up to {CFG['app']['max_upload_mb']} MB)",
                              type=["jpg", "jpeg", "png"])
    sample = st.selectbox("Or try a sample from the test set", ["(none)"] + list(SAMPLES), index=1 if SAMPLES else 0)
    st.header("Segmentation settings")
    threshold = st.slider("Coral probability threshold", 0.05, 0.95, default_t, 0.05,
                          help="Lower finds more coral (and more false alarms). Default tuned on the validation split.")
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
    morph = st.selectbox("Mask clean-up", ["none", "open", "close", "open_close"],
                         index=["none", "open", "close", "open_close"].index(default_m),
                         help="Open removes specks; close fills small holes.")
    kernel = st.slider("Clean-up kernel size (px)", 3, 21, int(pp["kernel_size"]), 2)
    min_region = st.number_input("Ignore coral regions smaller than (px)", min_value=0, value=int(pp["min_region_px"]), step=50)
    st.caption(f"Model: {ARCH_LABEL.get(sel.get('arch', 'unet'), sel.get('arch'))}. Running on {predictor.device.type.upper()}.")

# ---- choose the input: an upload wins over a sample
src_bytes, src_name = None, None
if upload is not None:
    src_bytes, src_name = upload.getvalue(), upload.name
elif sample != "(none)":
    src_bytes, src_name = SAMPLES[sample].read_bytes(), SAMPLES[sample].name

if src_bytes is None:
    st.info("Upload a JPG or PNG underwater photo in the sidebar, or pick one of the samples.")
    st.stop()

# ---- validate (same checks as the Gradio app) via a temp file with the original extension
suffix = Path(src_name).suffix.lower()
with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
    tmp.write(src_bytes)
    tmp_path = tmp.name
try:
    rgb = load_upload(tmp_path, CFG["app"]["max_upload_mb"])
except UploadError as e:
    st.error(f"Upload rejected. {e}")
    st.stop()
finally:
    os.unlink(tmp_path)

# ---- run the network once per image; settings changes reuse the probability map
key = hashlib.sha1(src_bytes).hexdigest()
if st.session_state.get("prob_key") != key:
    with st.spinner("Segmenting coral ..."):
        t0 = time.perf_counter()
        st.session_state["prob"] = predictor.predict_proba(rgb)
        st.session_state["infer_ms"] = (time.perf_counter() - t0) * 1000
        st.session_state["prob_key"] = key
a = analyse(st.session_state["prob"], st.session_state["infer_ms"], threshold, morph, int(kernel), int(min_region))
h, w = rgb.shape[:2]

c1, c2 = st.columns(2)
c1.image(rgb, caption=f"Original photo ({src_name})", width="stretch")
c2.image(render_overlay(rgb, a.mask, opacity), caption="Coral overlay", width="stretch")
st.markdown("<div class='cv-legend'><span><i style='background:#ff5c8d'></i>Coral (segmented)</span>"
            "<span><i style='background:#7a8a91'></i>Background: everything else, left unchanged</span></div>",
            unsafe_allow_html=True)

c3, c4 = st.columns([5, 4])
mask_u8 = (a.mask * 255).astype(np.uint8)
c3.image(mask_u8, caption="Binary coral mask (white = coral, black = background)", width="stretch")
with c4:
    st.markdown(stats_html(a, h, w, predictor.device.type), unsafe_allow_html=True)
    buf = io.BytesIO()
    Image.fromarray(mask_u8, mode="L").save(buf, format="PNG")
    st.download_button("Download coral mask (PNG, original size)", buf.getvalue(),
                       file_name=f"{Path(src_name).stem}_coral_mask.png", mime="image/png")

st.caption("Dataset: CoralscapesV2 (Sauder et al., ECCV 2026 Workshop on Marine Vision), Apache-2.0. "
           "Sample images are from its test split. Coverage is a share of image pixels, not a physical area.")
