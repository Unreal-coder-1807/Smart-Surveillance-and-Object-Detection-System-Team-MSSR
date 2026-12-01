"""Object detection: Ultralytics YOLO (pretrained yolov8n.pt), loaded once per detector.

Handbook section 4.5. Returns detection dicts: class_name, confidence, x1, y1, x2, y2, track_id.
Inference runs on the resized BGR frame, so boxes are already in displayed-frame coordinates.

`YoloBase` holds what detection and tracking share (weights, device, class filter,
result conversion); `ObjectDetector` adds plain per-frame detection.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import Config

log = logging.getLogger(__name__)

# OpenCV's thread count before Ultralytics is imported (Ultralytics sets it to 0 = single thread).
_CV_DEFAULT_THREADS = cv2.getNumThreads()


def resolve_device(requested: str) -> tuple[str, Optional[str]]:
    """Map cfg.yolo_device to a usable device. Returns (device, note); note explains a fallback."""
    import torch

    req = (requested or "auto").strip().lower()
    has_cuda = torch.cuda.is_available()
    if req == "auto":
        return ("cuda:0", None) if has_cuda else ("cpu", None)
    if req == "cpu":
        return "cpu", None
    if not has_cuda:
        return "cpu", f"CUDA requested ({requested}) but not available; using CPU"
    return req, None


def _is_cuda_error(e: BaseException) -> bool:
    text = str(e).lower()
    return "cuda" in text or "cudnn" in text or "out of memory" in text


class YoloBase:
    """Loads one YOLO instance from cfg.yolo_weights. Subclasses set `module` for error messages."""

    module = "object_detection"

    def __init__(self, cfg: Config):
        if not cfg.yolo_weights.is_file():
            # Not in the repository (models/ is git-ignored), e.g. on a fresh cloud deployment.
            from download_weights import ensure_weights

            try:
                ensure_weights(cfg)
            except Exception as e:  # noqa: BLE001 - re-raised with module name and fix
                raise FileNotFoundError(
                    f"{self.module}: weights not found at {cfg.yolo_weights} and the download failed "
                    f"({type(e).__name__}: {e}); run: python download_weights.py"
                ) from e
        from ultralytics import YOLO

        # Importing Ultralytics calls cv2.setNumThreads(0) (meant for its training DataLoader).
        # That makes every other OpenCV step single-threaded: measured Haar 347 -> 94 ms,
        # OCR 5.1 -> 2.1 s, HOG 145 -> 34 ms once restored.
        cv2.setNumThreads(cfg.opencv_threads or _CV_DEFAULT_THREADS)

        self.cfg = cfg
        self.model = YOLO(str(cfg.yolo_weights))
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self.device, self.device_note = resolve_device(cfg.yolo_device)
        if self.device_note:
            log.warning("%s: %s", self.module, self.device_note)

    def class_ids(self, names: Optional[list[str]]) -> Optional[list[int]]:
        """Map class names to model ids. None means all classes."""
        if names is None:
            return None
        lookup = {n.lower(): i for i, n in self.names.items()}
        unknown = [n for n in names if n.lower() not in lookup]
        if unknown:
            raise ValueError(f"{self.module}: unknown class names {unknown}")
        return [lookup[n.lower()] for n in names]

    def _check_frame(self, frame: Any) -> None:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"{self.module}: expected a BGR frame (H, W, 3), got "
                f"{None if frame is None else getattr(frame, 'shape', type(frame))}"
            )

    def _run(self, infer: Callable[[], Any]):
        """Run `infer`; on a CUDA failure switch to CPU once and retry."""
        try:
            return infer()
        except Exception as e:  # noqa: BLE001 - only CUDA failures are retried, rest re-raised
            if self.device == "cpu" or not _is_cuda_error(e):
                raise
            self.device_note = f"CUDA inference failed ({type(e).__name__}); switched to CPU"
            log.warning("%s: %s", self.module, self.device_note)
            self.device = "cpu"
            return infer()

    def _to_records(self, result) -> list[dict[str, Any]]:
        """Ultralytics result -> detection dicts (plain Python), highest confidence first."""
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        records = []
        for xyxy, conf, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), ids):
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            records.append({
                "class_name": self.names[int(cls)],
                "confidence": round(float(conf), 4),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "track_id": None if tid is None else int(tid),
            })
        records.sort(key=lambda d: d["confidence"], reverse=True)
        return records


class ObjectDetector(YoloBase):
    """Per-frame YOLO detection. Create once per session; weights load in __init__ and are reused."""

    module = "object_detection"

    def _predict(self, frame: np.ndarray, cfg: Config):
        return self.model.predict(
            frame,
            conf=cfg.yolo_conf,
            iou=cfg.yolo_iou,
            classes=self.class_ids(cfg.yolo_classes),
            device=self.device,
            verbose=False,
        )[0]

    def detect(self, frame: np.ndarray, cfg: Optional[Config] = None) -> list[dict[str, Any]]:
        """Run YOLO on a BGR frame (not modified). Sorted by confidence, highest first.

        `cfg` overrides the per-run settings (conf, IoU, classes); defaults to the init config.
        track_id is always None here; use tracking.ObjectTracker for IDs.
        """
        cfg = cfg or self.cfg
        self._check_frame(frame)
        result = self._run(lambda: self._predict(frame, cfg))
        records = self._to_records(result)
        for r in records:
            r["track_id"] = None
        return records


def best_of_class(detections: list[dict[str, Any]], class_name: str) -> Optional[dict[str, Any]]:
    """Highest-confidence detection of `class_name`, or None."""
    matches = [d for d in detections if d["class_name"] == class_name]
    return max(matches, key=lambda d: d["confidence"]) if matches else None
