"""File I/O: load images/videos, write annotated outputs, serialize per-frame records to JSON/CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import cv2
import numpy as np


# --- results serialization ---------------------------------------------------------

FRAME_CSV_FIELDS = [
    "frame_index", "timestamp_sec", "object_count", "track_ids", "face_count", "motion_region_count",
    "foreground_ratio", "mean_flow", "ocr_ran", "ocr_word_count", "ocr_mean_confidence", "ocr_text",
    "processing_ms", "errors",
]
BOX_CSV_FIELDS = ["frame_index", "timestamp_sec", "kind", "label", "confidence", "track_id",
                  "x1", "y1", "x2", "y2", "area"]


def save_json(obj: Any, path: str | Path) -> Path:
    """Write plain-Python data as indented UTF-8 JSON. Fails loudly on numpy values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def frame_rows(records: Iterable[dict]) -> list[dict]:
    """One summary row per frame record (counts, motion, OCR, timing, errors)."""
    rows = []
    for r in records:
        m = r["metrics"]
        rows.append({
            "frame_index": r["frame_index"], "timestamp_sec": r["timestamp_sec"],
            "object_count": len(r["detections"]),
            "track_ids": " ".join(str(d["track_id"]) for d in r["detections"] if d.get("track_id") is not None),
            "face_count": len(r["faces"]), "motion_region_count": len(r["motion_regions"]),
            "foreground_ratio": m.get("foreground_ratio"), "mean_flow": m.get("mean_flow"),
            "ocr_ran": m.get("ocr_ran", False), "ocr_word_count": m.get("ocr_word_count"),
            "ocr_mean_confidence": m.get("ocr_mean_confidence"), "ocr_text": r["ocr_text"],
            "processing_ms": m.get("processing_ms"), "errors": " | ".join(m.get("errors", {}).values()),
        })
    return rows


def box_rows(records: Iterable[dict]) -> list[dict]:
    """One row per box: kind = object (YOLO), face (Haar) or motion (MOG2 region)."""
    rows = []
    for r in records:
        base = {"frame_index": r["frame_index"], "timestamp_sec": r["timestamp_sec"]}
        for d in r["detections"]:
            rows.append({**base, "kind": "object", "label": d["class_name"], "confidence": d["confidence"],
                         "track_id": d.get("track_id"), **{k: d[k] for k in ("x1", "y1", "x2", "y2")}})
        for f in r["faces"]:
            rows.append({**base, "kind": "face", "label": "face", **{k: f[k] for k in ("x1", "y1", "x2", "y2")}})
        for g in r["motion_regions"]:
            rows.append({**base, "kind": "motion", "label": "motion", "area": g["area"],
                         **{k: g[k] for k in ("x1", "y1", "x2", "y2")}})
    return rows


def save_csv(rows: list[dict], path: str | Path, fields: list[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def save_results(records: list[dict], out_dir: str | Path, summary: Optional[dict] = None) -> dict[str, str]:
    """Write records.json, frames.csv, detections.csv (and summary.json). Returns name -> path."""
    out_dir = Path(out_dir)
    paths = {
        "records_json": save_json(records, out_dir / "records.json"),
        "frames_csv": save_csv(frame_rows(records), out_dir / "frames.csv", FRAME_CSV_FIELDS),
        "detections_csv": save_csv(box_rows(records), out_dir / "detections.csv", BOX_CSV_FIELDS),
    }
    if summary is not None:
        paths["summary_json"] = save_json(summary, out_dir / "summary.json")
    return {k: str(v) for k, v in paths.items()}


def save_image(img: np.ndarray, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"io_utils: could not write {path}")
    return str(path)


def iter_video_frames(
    path: str | Path, stride: int = 1, max_frames: Optional[int] = None, start_sec: float = 0.0
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_sec, bgr_frame) for every `stride`-th frame.

    frame_index is the index in the source video. Skipped frames are grabbed without
    decoding. Stops after `max_frames` yielded frames. Raises ValueError if unreadable.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"io_utils: cannot open video {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        index = 0
        if start_sec > 0:
            index = int(round(start_sec * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        stride = max(1, int(stride))
        yielded = 0
        while max_frames is None or yielded < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield index, round(index / fps, 3), frame
            yielded += 1
            for _ in range(stride - 1):  # skip without decoding
                if not cap.grab():
                    return
            index += stride
    finally:
        cap.release()


def video_info(path: str | Path) -> dict:
    """Basic properties of a video file as plain Python values."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"io_utils: cannot open video {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": float(fps), "frame_count": n, "duration_sec": round(n / fps, 2)}
    finally:
        cap.release()


class VideoWriter:
    """H.264 MP4 writer (via imageio-ffmpeg) that plays in browsers and Streamlit.

    Takes BGR frames of a fixed size. Use as a context manager:
        with VideoWriter(path, fps) as w: w.write(frame)
    """

    def __init__(self, path: str | Path, fps: float):
        self.path = Path(path)
        self.fps = float(fps)
        self.size: Optional[tuple[int, int]] = None
        self.frames_written = 0
        self._gen = None

    def _open(self, width: int, height: int) -> None:
        import imageio_ffmpeg

        if width % 2 or height % 2:
            raise ValueError(f"io_utils: H.264 needs even frame sizes, got {width}x{height}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        self._gen = imageio_ffmpeg.write_frames(
            str(self.path), self.size, fps=self.fps, codec="libx264", pix_fmt_out="yuv420p",
            macro_block_size=2, quality=7, ffmpeg_log_level="error",
        )
        self._gen.send(None)

    def write(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if self._gen is None:
            self._open(w, h)
        elif (w, h) != self.size:
            raise ValueError(f"io_utils: frame size {w}x{h} differs from video size {self.size}")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._gen.send(np.ascontiguousarray(rgb).tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
