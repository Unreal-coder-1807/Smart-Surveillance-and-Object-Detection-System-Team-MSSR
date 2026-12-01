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


# --- motion -------------------------------------------------------------------

MOTION_COLOR = (0, 165, 255)  # orange
FLOW_COLOR = (0, 255, 255)  # yellow


def draw_motion_regions(frame: np.ndarray, regions: list[dict], show_area: bool = False) -> np.ndarray:
    """Copy of `frame` with background-subtraction regions as thin orange outlines.

    Kept thin and unlabelled by default so track IDs drawn on the same frame stay readable;
    `show_area=True` adds a "Motion <area>px" label under each region.
    """
    out = frame.copy()
    for r in regions:
        cv2.rectangle(out, (r["x1"], r["y1"]), (r["x2"], r["y2"]), MOTION_COLOR, 1)
        if show_area:
            _label(out, f"Motion {r['area']}px", r["x1"], r["y2"] + 16, MOTION_COLOR)
    return out


def draw_flow_arrows(
    frame: np.ndarray, flow: np.ndarray, step: int = 16, min_magnitude: float = 1.0, scale: float = 3.0
) -> np.ndarray:
    """Copy of `frame` with dense optical flow sampled every `step` px and drawn as arrows.

    Vectors shorter than `min_magnitude` px/frame are skipped; `scale` lengthens arrows for visibility.
    """
    out = frame.copy()
    h, w = flow.shape[:2]
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step].reshape(2, -1)
    fx, fy = flow[ys, xs].T
    keep = np.hypot(fx, fy) >= min_magnitude
    for x, y, dx, dy in zip(xs[keep], ys[keep], fx[keep], fy[keep]):
        end = (int(round(x + dx * scale)), int(round(y + dy * scale)))
        cv2.arrowedLine(out, (int(x), int(y)), end, FLOW_COLOR, 1, cv2.LINE_AA, tipLength=0.3)
    return out


# --- tracking -----------------------------------------------------------------

UNTRACKED_COLOR = (160, 160, 160)


def track_color(track_id: int) -> tuple[int, int, int]:
    """Stable, well-separated BGR colour per track ID (golden-ratio hue spacing)."""
    hue = int((track_id * 0.61803398875 % 1.0) * 179)
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_tracks(
    frame: np.ndarray,
    detections: list[dict],
    trails: Optional[dict[int, list[tuple[int, int]]]] = None,
) -> np.ndarray:
    """Copy of `frame` with tracked boxes labelled "#id class conf", one colour per ID.

    Boxes without a track_id are drawn grey. `trails` maps track_id -> recent box centres
    and is drawn as a polyline so ID persistence is visible across frames.
    """
    out = frame.copy()
    for tid, pts in (trails or {}).items():
        if len(pts) > 1:
            cv2.polylines(out, [np.int32(pts)], False, track_color(tid), 2, cv2.LINE_AA)
    for d in detections:
        tid = d.get("track_id")
        color = UNTRACKED_COLOR if tid is None else track_color(tid)
        cv2.rectangle(out, (d["x1"], d["y1"]), (d["x2"], d["y2"]), color, 2)
        prefix = "#?" if tid is None else f"#{tid}"
        _label(out, f"{prefix} {d['class_name']} {d['confidence']:.2f}", d["x1"], d["y1"], color)
    return out


# --- status bar -------------------------------------------------------------------


def draw_hud(frame: np.ndarray, text: str) -> np.ndarray:
    """Copy of `frame` with a one-line status bar (e.g. frame index, counts, FPS) at the top left."""
    out = frame.copy()
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (min(out.shape[1], tw + 12), th + base + 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, dst=out)
    cv2.putText(out, text, (6, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --- OCR ------------------------------------------------------------------------


def draw_ocr_boxes(frame: np.ndarray, boxes: list[dict], show_text: bool = False) -> np.ndarray:
    """Copy of `frame` with OCR word boxes coloured by confidence (green >= 80, yellow >= 65, else red).

    Words are not labelled by default (a page has hundreds); `show_text=True` adds them.
    """
    out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    for b in boxes:
        c = b["confidence"]
        color = (0, 180, 0) if c >= 80 else (0, 200, 255) if c >= 65 else (0, 0, 255)
        cv2.rectangle(out, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, 2)
        if show_text:
            _label(out, b["text"], b["x1"], b["y1"], color)
    return out
