"""Overlay drawing on a COPY of the BGR frame: boxes, labels, track IDs, motion regions, flow arrows.

Every function returns a new image and never modifies its input.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

DETECTION_COLOR = (255, 160, 0)  # BGR
FACE_COLOR = (0, 200, 0)
HIGHLIGHT_COLOR = (0, 0, 255)


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Filled label whose bottom-left is at (x, y), kept inside the image."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    h, w = img.shape[:2]
    x = max(0, min(x, w - tw - 4))
    y = max(th + base + 2, min(y, h))
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_detections(
    frame: np.ndarray,
    detections: list[dict],
    highlight_bbox: Optional[Sequence[int]] = None,
    highlight_label: str = "HOG ROI",
) -> np.ndarray:
    """Copy of `frame` with YOLO boxes labelled "class conf" (and "#id" when tracked).

    Optionally outlines one extra box (e.g. the HOG ROI) in red.
    """
    out = frame.copy()
    for d in detections:
        cv2.rectangle(out, (d["x1"], d["y1"]), (d["x2"], d["y2"]), DETECTION_COLOR, 2)
        text = f"{d['class_name']} {d['confidence']:.2f}"
        if d.get("track_id") is not None:
            text = f"#{d['track_id']} {text}"
        _label(out, text, d["x1"], d["y1"], DETECTION_COLOR)
    if highlight_bbox is not None:
        x1, y1, x2, y2 = (int(v) for v in highlight_bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), HIGHLIGHT_COLOR, 3)
        _label(out, highlight_label, x1, y2 + 18, HIGHLIGHT_COLOR)
    return out


def draw_faces(frame: np.ndarray, faces: list[dict], label: str = "Face") -> np.ndarray:
    """Copy of `frame` with Haar face boxes labelled "Face" (detection only, not identity)."""
    out = frame.copy()
    for f in faces:
        cv2.rectangle(out, (f["x1"], f["y1"]), (f["x2"], f["y2"]), FACE_COLOR, 2)
        _label(out, label, f["x1"], f["y1"], FACE_COLOR)
    return out
