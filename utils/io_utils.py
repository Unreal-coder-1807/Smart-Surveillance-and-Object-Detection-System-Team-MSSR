"""File I/O: load images/videos, write annotated outputs, serialize per-frame records to JSON/CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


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
