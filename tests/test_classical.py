"""Classical CV tests (handbook T01, T02): preprocessing, segmentation and HOG on
assets/sample_image.jpg. Every output image is saved to outputs/classical/.

Run:  python -m pytest tests/test_classical.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402
from modules.features import extract_hog  # noqa: E402
from modules.preprocessing import preprocess  # noqa: E402
from modules.segmentation import segment  # noqa: E402

CFG = Config()
OUT = CFG.outputs_dir / "classical"


def save(name: str, image: np.ndarray) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    assert cv2.imwrite(str(path), image), f"could not write {path}"
    assert path.stat().st_size > 0
    return path


def expected_hog_length(cfg: Config) -> int:
    win_w, win_h = cfg.hog_window
    cw, ch = cfg.hog_pixels_per_cell
    bx, by = cfg.hog_cells_per_block
    blocks_x = win_w // cw - bx + 1
    blocks_y = win_h // ch - by + 1
    return blocks_x * blocks_y * bx * by * cfg.hog_orientations


@pytest.fixture(scope="module")
def original() -> np.ndarray:
    img = cv2.imread(str(CFG.sample_image))
    assert img is not None, f"missing sample image {CFG.sample_image}"
    return img


@pytest.fixture(scope="module")
def pre(original):
    return preprocess(original, CFG)


# --- T01 preprocessing ------------------------------------------------------

def test_preprocess_outputs(original, pre):
    resized, gray, enhanced = pre["resized"], pre["gray"], pre["enhanced"]
    h, w = resized.shape[:2]
    assert w <= CFG.max_width and h <= CFG.max_height
    assert resized.ndim == 3 and resized.shape[2] == 3
    assert gray.shape == (h, w) and enhanced.shape == (h, w)
    assert gray.dtype == enhanced.dtype == np.uint8
    # Aspect ratio preserved (within one pixel of rounding).
    oh, ow = original.shape[:2]
    assert abs(w / h - ow / oh) < 0.01
    assert pre["scale"] == pytest.approx(w / ow, rel=0.01)
    # CLAHE should change the image and usually widens contrast.
    assert not np.array_equal(gray, enhanced)

    save("01_original.jpg", original)
    save("02_resized.jpg", resized)
    save("03_gray.png", gray)
    save("04_enhanced_clahe.png", enhanced)
    save("05_gray_vs_enhanced.png", np.hstack([gray, enhanced]))


def test_preprocess_does_not_modify_input(original):
    before = original.copy()
    out = preprocess(original, CFG)
    out["resized"][:] = 0  # mutating the output must not reach the input
    assert np.array_equal(original, before)


def test_preprocess_rejects_bad_input():
    with pytest.raises(ValueError, match="preprocessing"):
        preprocess(None, CFG)
    with pytest.raises(ValueError, match="preprocessing"):
        preprocess(np.zeros((0, 0, 3), np.uint8), CFG)


def test_preprocess_accepts_gray_and_bgra():
    gray = np.full((50, 80), 128, np.uint8)
    bgra = np.full((50, 80, 4), 128, np.uint8)
    for img in (gray, bgra):
        out = preprocess(img, CFG)
        assert out["resized"].shape == (50, 80, 3)  # small input is not upscaled


# --- T02 segmentation -------------------------------------------------------

def test_segmentation_outputs(pre):
    frame_before = pre["resized"].copy()
    seg = segment(pre["gray"], pre["resized"], CFG)
    h, w = pre["gray"].shape
    for key in ("edges", "mask"):
        assert seg[key].shape == (h, w)
        assert set(np.unique(seg[key])) <= {0, 255}
        assert seg[key].any(), f"{key} is empty"
    assert seg["contours_image"].shape == pre["resized"].shape
    assert seg["contour_count"] > 0
    assert np.array_equal(pre["resized"], frame_before), "segment() modified the input frame"

    save("06_edges_canny.png", seg["edges"])
    save("07_mask_adaptive.png", seg["mask"])
    save("08_contours.jpg", seg["contours_image"])


@pytest.mark.parametrize("method", ["otsu", "binary"])
def test_segmentation_other_threshold_methods(pre, method):
    cfg = Config(threshold_method=method)
    seg = segment(pre["gray"], pre["resized"], cfg)
    assert seg["mask"].any()
    save(f"07_mask_{method}.png", seg["mask"])


def test_segmentation_rejects_mismatched_sizes(pre):
    with pytest.raises(ValueError, match="segmentation"):
        segment(pre["gray"], pre["resized"][:10], CFG)


# --- T02 HOG ----------------------------------------------------------------

def test_hog_full_frame(pre):
    out = extract_hog(pre["gray"], CFG)
    win_w, win_h = CFG.hog_window
    assert out["shape"] == (expected_hog_length(CFG),)
    assert isinstance(out["shape"][0], int)
    assert out["visualization"].shape == (win_h, win_w)
    assert out["visualization"].dtype == np.uint8
    assert np.isfinite(out["descriptor"]).all() and out["descriptor"].any()

    save("09_hog_window.png", out["window"])
    save("10_hog_visualization.png", out["visualization"])
    big = cv2.resize(np.hstack([out["window"], out["visualization"]]), None, fx=3, fy=3,
                     interpolation=cv2.INTER_NEAREST)
    save("11_hog_window_vs_vis_x3.png", big)


def test_hog_roi(pre):
    h, w = pre["gray"].shape
    bbox = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    out = extract_hog(pre["gray"], CFG, bbox=bbox)
    assert out["shape"] == (expected_hog_length(CFG),)
    save("12_hog_roi_visualization.png", out["visualization"])


def test_hog_rejects_empty_bbox(pre):
    with pytest.raises(ValueError, match="features"):
        extract_hog(pre["gray"], CFG, bbox=(10, 10, 10, 10))
