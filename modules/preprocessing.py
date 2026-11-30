"""Preprocessing: validate input, aspect-preserving resize, BGR->gray, CLAHE enhancement.

Handbook section 4.1. Input is a BGR frame; it is never modified in place.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from config import Config


def validate_image(image: Any) -> np.ndarray:
    """Return `image` as a 3-channel BGR uint8 array, or raise ValueError.

    Accepts BGR, BGRA and single-channel input. The result is always a new array.
    """
    if image is None:
        raise ValueError("preprocessing: image is None (file missing, unreadable or corrupt)")
    if not isinstance(image, np.ndarray):
        raise ValueError(f"preprocessing: expected numpy.ndarray, got {type(image).__name__}")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(f"preprocessing: unsupported image shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"preprocessing: expected uint8 pixels, got {image.dtype}")

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    channels = image.shape[2]
    if channels == 3:
        return image.copy()
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if channels == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    raise ValueError(f"preprocessing: unsupported channel count {channels}")


def resize_keep_aspect(image: np.ndarray, max_width: int, max_height: int) -> tuple[np.ndarray, float]:
    """Shrink to fit inside max_width x max_height, keeping aspect ratio. Never upscales.

    Returns (resized_copy, scale) where scale = resized / original.
    """
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale >= 1.0:
        return image.copy(), 1.0
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA), scale


def preprocess(image: np.ndarray, cfg: Config) -> dict[str, Any]:
    """Return {resized, gray, enhanced, scale}.

    - resized: BGR frame that is displayed and used by every later module
    - gray: grayscale of `resized`
    - enhanced: CLAHE applied to `gray`
    - scale: resized size / original size (multiply original coordinates by this)
    """
    bgr = validate_image(image)
    resized, scale = resize_keep_aspect(bgr, cfg.max_width, cfg.max_height)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=tuple(cfg.clahe_tile_grid))
    enhanced = clahe.apply(gray)
    return {"resized": resized, "gray": gray, "enhanced": enhanced, "scale": float(scale)}
