"""Tests for post-processing statistics and upload validation (synthetic images written to tmp)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.inference.app_logic import UploadError, load_upload, mask_to_png, render_overlay
from src.postprocessing.postprocess import coverage_stats, morphology, postprocess, remove_small_regions


def test_coverage_stats_regions() -> None:
    m = np.zeros((10, 20), np.uint8)
    m[0:2, 0:2] = 1          # 4 px
    m[5:9, 10:15] = 1        # 20 px
    s = coverage_stats(m)
    assert (s.coral_pixels, s.total_pixels, s.n_regions, s.largest_region_px) == (24, 200, 2, 20)
    assert s.coverage_pct == pytest.approx(12.0) and s.background_pct == pytest.approx(88.0)


def test_empty_mask_stats() -> None:
    s = coverage_stats(np.zeros((5, 5), np.uint8))
    assert s.coral_pixels == 0 and s.n_regions == 0 and s.largest_region_px == 0


def test_small_region_removal_and_opening() -> None:
    m = np.zeros((30, 30), np.uint8)
    m[1, 1] = 1
    m[10:20, 10:20] = 1
    assert coverage_stats(remove_small_regions(m, 5)).n_regions == 1
    assert morphology(m, "open", 3)[1, 1] == 0 and morphology(m, "open", 3)[15, 15] == 1
    with pytest.raises(ValueError):
        morphology(m, "dilate", 3)


def test_postprocess_threshold() -> None:
    prob = np.array([[0.2, 0.6], [0.5, 0.9]], np.float32)
    mask, s = postprocess(prob, 0.55)
    np.testing.assert_array_equal(mask, [[0, 1], [0, 1]])
    assert s.coverage_pct == 50.0
    with pytest.raises(ValueError):
        postprocess(prob, 1.5)


def test_overlay_opacity_extremes() -> None:
    img = np.full((4, 4, 3), 100, np.uint8)
    m = np.zeros((4, 4), np.uint8); m[0, 0] = 1
    assert (render_overlay(img, m, 0.0) == img).all()
    o = render_overlay(img, m, 1.0)
    assert tuple(o[0, 0]) == (255, 92, 141) and tuple(o[1, 1]) == (100, 100, 100)


def test_mask_png_roundtrip() -> None:
    m = np.zeros((7, 9), np.uint8); m[2:4, 3:6] = 1
    back = np.asarray(Image.open(mask_to_png(m)))
    assert back.shape == (7, 9) and set(np.unique(back)) == {0, 255}


def test_upload_validation(tmp_path) -> None:  # noqa: ANN001
    ok = tmp_path / "ok.jpg"
    Image.fromarray(np.zeros((100, 200, 3), np.uint8)).save(ok)
    assert load_upload(ok).shape == (100, 200, 3)
    rgba = tmp_path / "rgba.png"
    Image.fromarray(np.zeros((80, 80, 4), np.uint8)).save(rgba)
    assert load_upload(rgba).shape == (80, 80, 3)

    bad_ext = tmp_path / "x.gif"
    Image.fromarray(np.zeros((80, 80, 3), np.uint8)).save(bad_ext)
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
    tiny = tmp_path / "tiny.png"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(tiny)
    disguised = tmp_path / "fake.png"
    Image.fromarray(np.zeros((80, 80, 3), np.uint8)).save(disguised, format="BMP")
    big = tmp_path / "big.png"
    big.write_bytes(b"0" * (2 * 2 ** 20))
    for p in (bad_ext, corrupt, tiny, disguised):
        with pytest.raises(UploadError):
            load_upload(p)
    with pytest.raises(UploadError, match="limit"):
        load_upload(big, max_mb=1)
