"""UI-independent logic for the CoralVision app (upload validation, rendering, result packaging)."""

from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.postprocessing.postprocess import CoverageStats, postprocess

ALLOWED_FORMATS = {"JPEG", "PNG"}
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
MAX_PIXELS = 40_000_000          # decompression-bomb guard (~ 8000 x 5000)
MIN_SIDE = 64
OVERLAY_RGB = np.array([255, 92, 141], np.float32)   # coral pink, distinct from water blues


class UploadError(ValueError):
    """Raised with a user-facing message when an upload cannot be used."""


def load_upload(path: str | os.PathLike, max_mb: float = 15.0) -> np.ndarray:
    """Validate an uploaded file and return it as an RGB uint8 array.

    Checks extension, file size, real decoded format (not just the name), pixel count and
    minimum size. Any failure raises :class:`UploadError` with a message for the user.
    """
    p = Path(path)
    if p.suffix.lower() not in ALLOWED_EXT:
        raise UploadError(f"'{p.name}' is not a JPG or PNG file. Upload a .jpg, .jpeg or .png image.")
    size_mb = p.stat().st_size / 2 ** 20
    if size_mb > max_mb:
        raise UploadError(f"The file is {size_mb:.1f} MB. The limit is {max_mb:.0f} MB, so resize or compress it first.")
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(p) as im:
            fmt = im.format
            im.verify()
        with Image.open(p) as im:
            if im.width * im.height > MAX_PIXELS:
                raise UploadError(f"The image is {im.width}x{im.height} px, too large to process. Keep it under 40 megapixels.")
            if min(im.size) < MIN_SIDE:
                raise UploadError(f"The image is only {im.width}x{im.height} px. Use an image at least {MIN_SIDE} px on each side.")
            rgb = np.asarray(im.convert("RGB"))
    except UploadError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as e:
        raise UploadError(f"'{p.name}' could not be read as an image. The file may be corrupted ({type(e).__name__}).") from e
    if fmt not in ALLOWED_FORMATS:
        raise UploadError(f"'{p.name}' contains {fmt} data, not JPG or PNG. Convert it to JPG or PNG first.")
    return rgb


def render_overlay(rgb: np.ndarray, mask: np.ndarray, opacity: float) -> np.ndarray:
    """Blend the coral mask over the image with the chosen opacity (0..1)."""
    a = float(np.clip(opacity, 0.0, 1.0))
    out = rgb.astype(np.float32)
    m = mask.astype(bool)
    out[m] = out[m] * (1 - a) + OVERLAY_RGB * a
    return out.astype(np.uint8)


def mask_to_png(mask: np.ndarray, stem: str = "coral_mask") -> str:
    """Save the binary mask (coral = 255) as a PNG at original resolution; return its path."""
    fd, path = tempfile.mkstemp(prefix=f"{stem}_", suffix=".png")
    os.close(fd)
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(path)
    return path


@dataclass
class Analysis:
    mask: np.ndarray
    stats: CoverageStats
    infer_ms: float


def analyse(prob: np.ndarray, infer_ms: float, threshold: float, morphology: str, kernel: int,
            min_region_px: int) -> Analysis:
    """Post-process a probability map with the UI settings."""
    mask, stats = postprocess(prob, threshold, morphology, kernel, min_region_px)
    return Analysis(mask, stats, infer_ms)


def stats_html(a: Analysis, h: int, w: int, device: str) -> str:
    """Readout panel: coverage gauge plus a compact measurement table."""
    s = a.stats
    cov = s.coverage_pct
    return f"""
<div class="cv-readout">
  <div class="cv-gauge" role="img" aria-label="Visible coral coverage {cov:.1f} percent">
    <div class="cv-gauge-fill" style="width:{cov:.2f}%"></div>
  </div>
  <p class="cv-cover"><span class="cv-cover-num">{cov:.1f}%</span> visible coral coverage</p>
  <table class="cv-table">
    <tr><th scope="row">Background</th><td>{s.background_pct:.1f}%</td></tr>
    <tr><th scope="row">Coral pixels</th><td>{s.coral_pixels:,} of {s.total_pixels:,}</td></tr>
    <tr><th scope="row">Coral regions</th><td>{s.n_regions:,}</td></tr>
    <tr><th scope="row">Largest region</th><td>{s.largest_region_px:,} px</td></tr>
    <tr><th scope="row">Image size</th><td>{w} x {h} px</td></tr>
    <tr><th scope="row">Inference time</th><td>{a.infer_ms:.0f} ms on {device.upper()}</td></tr>
  </table>
  <p class="cv-note">Sizes are in pixels. Physical area needs a calibrated scale, which these images do not have.</p>
</div>"""
