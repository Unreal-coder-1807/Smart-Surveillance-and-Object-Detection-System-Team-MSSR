"""Feature extraction: HOG descriptor (skimage.feature.hog) on a fixed-size grayscale window/ROI.

Handbook section 4.3. HOG is a separate classical module; it is not what YOLO uses internally.
The ROI is padded to the window's aspect ratio before resizing so shapes are not distorted.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import cv2
import numpy as np
from skimage import exposure
from skimage.feature import hog

from config import Config


def clip_bbox(bbox: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    """Clip (x1, y1, x2, y2) to the image; raise ValueError if nothing is left."""
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, x2 = sorted((max(0, min(x1, width)), max(0, min(x2, width))))
    y1, y2 = sorted((max(0, min(y1, height)), max(0, min(y2, height))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"features: bbox {tuple(bbox)} is empty after clipping to image {width}x{height}")
    return x1, y1, x2, y2


def pad_to_aspect(
    image: np.ndarray, target_w: int, target_h: int, value: int = 0
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Center `image` on a constant border so its aspect ratio equals target_w:target_h.

    Only adds pixels, never crops. Returns (padded, (top, bottom, left, right)).
    """
    h, w = image.shape[:2]
    target = target_w / target_h
    if w / h > target:  # too wide: pad top and bottom
        new_w, new_h = w, max(h, round(w / target))
    else:  # too tall: pad left and right
        new_w, new_h = max(w, round(h * target)), h
    top = (new_h - h) // 2
    left = (new_w - w) // 2
    pad = (top, new_h - h - top, left, new_w - w - left)
    if not any(pad):
        return image.copy(), pad
    padded = cv2.copyMakeBorder(image, *pad, borderType=cv2.BORDER_CONSTANT, value=int(value))
    return padded, pad


def extract_hog(gray: np.ndarray, cfg: Config, bbox: Optional[Sequence[int]] = None) -> dict[str, Any]:
    """Return {descriptor, shape, visualization, window, roi, padding}.

    - bbox: optional (x1, y1, x2, y2) ROI in resized-frame coordinates; None = full frame
    - descriptor: 1-D float array (internal use; serialize `shape` instead)
    - shape: descriptor shape as a plain tuple
    - visualization: uint8 HOG image at the window size
    - window: the padded, resized grayscale patch HOG was computed on
    - roi: the clipped (x1, y1, x2, y2) actually used
    - padding: (top, bottom, left, right) pixels added before resizing
    """
    if gray is None or gray.ndim != 2:
        raise ValueError(f"features: gray must be a 2-D array, got {None if gray is None else gray.shape}")

    h, w = gray.shape
    x1, y1, x2, y2 = clip_bbox(bbox, w, h) if bbox is not None else (0, 0, w, h)
    crop = gray[y1:y2, x1:x2]

    win_w, win_h = cfg.hog_window
    padded, padding = pad_to_aspect(crop, win_w, win_h, cfg.hog_pad_value)
    interp = cv2.INTER_AREA if padded.shape[0] > win_h else cv2.INTER_LINEAR
    window = cv2.resize(padded, (win_w, win_h), interpolation=interp)

    descriptor, vis = hog(
        window,
        orientations=cfg.hog_orientations,
        pixels_per_cell=tuple(cfg.hog_pixels_per_cell),
        cells_per_block=tuple(cfg.hog_cells_per_block),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    vis_u8 = exposure.rescale_intensity(vis, out_range=(0, 255)).astype(np.uint8)
    return {
        "descriptor": descriptor,
        "shape": tuple(int(s) for s in descriptor.shape),
        "visualization": vis_u8,
        "window": window,
        "roi": (x1, y1, x2, y2),
        "padding": tuple(int(p) for p in padding),
    }
