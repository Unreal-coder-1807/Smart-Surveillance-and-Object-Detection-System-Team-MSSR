"""Pipeline orchestration: calls the modules in order and builds per-frame records.

Every record follows the shared data contract (handbook section 3.2) and holds
plain Python values only, so it can be written straight to JSON/CSV.
"""

from __future__ import annotations

from typing import Any, Optional

from config import Config


def empty_frame_record(frame_index: int = 0, timestamp_sec: Optional[float] = None) -> dict[str, Any]:
    """Return a per-frame record with every contract field present."""
    return {
        "frame_index": int(frame_index),
        "timestamp_sec": None if timestamp_sec is None else float(timestamp_sec),
        "detections": [],      # {class_name, confidence, x1, y1, x2, y2, track_id}
        "faces": [],           # {x1, y1, x2, y2}
        "motion_regions": [],  # {x1, y1, x2, y2, area}
        "ocr_text": "",
        "metrics": {},         # e.g. processing_ms, fps, counts
        "artifacts": {},       # name -> file path (str)
    }


class ModuleError(RuntimeError):
    """An error raised at a module boundary; the message starts with the module name."""

    def __init__(self, module: str, error: BaseException):
        super().__init__(f"[{module}] {type(error).__name__}: {error}")
        self.module = module


class Pipeline:
    """Holds the loaded models and per-stream state. Create once per session."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        cfg.ensure_dirs()
