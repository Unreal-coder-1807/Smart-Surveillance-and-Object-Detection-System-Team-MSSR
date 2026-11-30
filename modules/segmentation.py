"""Segmentation: Canny edges, binary/adaptive/Otsu threshold mask, optional contours.

Handbook section 4.2. Classical image processing only; masks are not semantic object masks.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from config import Config


def _odd(n: int, minimum: int) -> int:
    n = max(int(n), minimum)
    return n if n % 2 else n + 1


def threshold_mask(blurred: np.ndarray, cfg: Config) -> np.ndarray:
    """Binary mask (0/255) where dark structure on a lighter background is foreground (255)."""
    method = cfg.threshold_method
    if method == "adaptive":
        block = _odd(cfg.adaptive_block_size, 3)
        return cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, cfg.adaptive_c
        )
    if method == "otsu":
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return mask
    if method == "binary":
        _, mask = cv2.threshold(blurred, cfg.binary_threshold, 255, cv2.THRESH_BINARY_INV)
        return mask
    raise ValueError(f"segmentation: unknown threshold_method {method!r} (use adaptive, otsu or binary)")


def segment(gray: np.ndarray, frame: np.ndarray, cfg: Config) -> dict[str, Any]:
    """Return {edges, mask, contours_image, contour_count}.

    `gray` and `frame` must be the same resized image (grayscale and BGR). Neither is modified.
    """
    if gray is None or gray.ndim != 2:
        raise ValueError(f"segmentation: gray must be a 2-D array, got {None if gray is None else gray.shape}")
    if frame is None or frame.shape[:2] != gray.shape:
        raise ValueError(
            "segmentation: frame and gray sizes differ "
            f"({None if frame is None else frame.shape[:2]} vs {gray.shape}); pass the same resized frame"
        )

    k = _odd(cfg.blur_kernel, 1)
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
    mask = threshold_mask(blurred, cfg)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = [c for c in contours if cv2.contourArea(c) >= cfg.min_contour_area]
    contours_image = frame.copy()
    cv2.drawContours(contours_image, kept, -1, (0, 255, 0), 2)

    return {
        "edges": edges,
        "mask": mask,
        "contours_image": contours_image,
        "contour_count": len(kept),
    }
