"""Pipeline orchestration: calls the modules in order and builds per-frame records.

Every record follows the shared data contract (handbook section 3.2) and holds
plain Python values only, so it can be written straight to JSON/CSV.

Image order: preprocessing -> segmentation -> face_detection -> object_detection -> features (HOG).
YOLO runs before HOG so HOG can use the top-confidence person box as its ROI.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

import numpy as np

from config import Config
from modules import features, object_detection, preprocessing, segmentation
from modules.face_detection import FaceDetector
from modules.object_detection import ObjectDetector

HOG_SOURCE_PERSON = "person_roi"
HOG_SOURCE_FULL = "full_frame"


def empty_frame_record(frame_index: int = 0, timestamp_sec: Optional[float] = None) -> dict[str, Any]:
    """Return a per-frame record with every contract field present."""
    return {
        "frame_index": int(frame_index),
        "timestamp_sec": None if timestamp_sec is None else float(timestamp_sec),
        "detections": [],      # {class_name, confidence, x1, y1, x2, y2, track_id}
        "faces": [],           # {x1, y1, x2, y2}
        "motion_regions": [],  # {x1, y1, x2, y2, area}
        "ocr_text": "",
        "metrics": {},         # e.g. processing_ms, fps, counts, hog_source, errors
        "artifacts": {},       # name -> file path (str)
    }


class ModuleError(RuntimeError):
    """An error raised at a module boundary; the message starts with the module name."""

    def __init__(self, module: str, error: BaseException):
        super().__init__(f"[{module}] {type(error).__name__}: {error}")
        self.module = module


def _call(module: str, fn: Callable, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - re-raised with the module name
        raise ModuleError(module, e) from e


class Pipeline:
    """Holds the loaded models. Create once per session; pass a per-run Config to process_image."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        cfg.ensure_dirs()
        self._detector: Optional[ObjectDetector] = None
        self._faces: Optional[FaceDetector] = None

    @property
    def detector(self) -> ObjectDetector:
        """YOLO detector, loaded on first use and reused for every later frame."""
        if self._detector is None:
            self._detector = _call("object_detection", ObjectDetector, self.cfg)
        return self._detector

    @property
    def face_detector(self) -> FaceDetector:
        """Haar cascade, loaded on first use and reused."""
        if self._faces is None:
            self._faces = _call("face_detection", FaceDetector, self.cfg)
        return self._faces

    def warmup(self) -> None:
        """Load the models and run one blank YOLO inference so the first real frame isn't ~4 s slow."""
        self.face_detector
        blank = np.zeros((self.cfg.max_height, self.cfg.max_width, 3), np.uint8)
        _call("object_detection", self.detector.detect, blank)

    def process_image(self, image: np.ndarray, cfg: Optional[Config] = None) -> dict[str, Any]:
        """Run the enabled modules on one BGR image (not modified).

        Returns {"record": per-frame record, "images": {name: ndarray}}.
        Raises ModuleError only if preprocessing fails; any later module failure is
        stored in record["metrics"]["errors"][module] and the run continues.
        """
        cfg = cfg or self.cfg
        t0 = time.perf_counter()
        record = empty_frame_record(0, None)
        metrics = record["metrics"]
        errors: dict[str, str] = {}
        images: dict[str, np.ndarray] = {}

        pre = _call("preprocessing", preprocessing.preprocess, image, cfg)
        frame, gray = pre["resized"], pre["gray"]
        images.update(resized=frame, gray=gray, enhanced=pre["enhanced"])
        metrics["scale"] = pre["scale"]
        metrics["frame_size"] = [int(frame.shape[1]), int(frame.shape[0])]

        if cfg.enable_segmentation:
            try:
                seg = _call("segmentation", segmentation.segment, gray, frame, cfg)
                images.update(edges=seg["edges"], mask=seg["mask"], contours=seg["contours_image"])
                metrics["contour_count"] = seg["contour_count"]
            except ModuleError as e:
                errors[e.module] = str(e)

        if cfg.enable_faces:
            try:
                record["faces"] = _call("face_detection", self.face_detector.detect, gray)
                metrics["face_count"] = len(record["faces"])
            except ModuleError as e:
                errors[e.module] = str(e)

        if cfg.enable_objects:
            try:
                detector = self.detector
                record["detections"] = _call("object_detection", detector.detect, frame, cfg)
                metrics["object_count"] = len(record["detections"])
                metrics["yolo_device"] = detector.device
                if detector.device_note:
                    metrics["yolo_device_note"] = detector.device_note
            except ModuleError as e:
                errors[e.module] = str(e)

        if cfg.enable_hog:
            try:
                metrics.update(self._run_hog(gray, record["detections"], cfg, errors, images))
            except ModuleError as e:
                errors[e.module] = str(e)

        metrics["processing_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        metrics["errors"] = errors
        return {"record": record, "images": images}

    @staticmethod
    def _hog_roi(detections: list[dict], cfg: Config, errors: dict[str, str]) -> tuple[Optional[dict], str]:
        """Pick the HOG ROI detection and say why. Returns (detection or None, reason)."""
        if not cfg.enable_objects:
            return None, "object detection disabled"
        if "object_detection" in errors:
            return None, "object detection failed"
        best = object_detection.best_of_class(detections, cfg.hog_roi_class)
        if best is None:
            return None, f"no {cfg.hog_roi_class} detected"
        return best, f"top-confidence {cfg.hog_roi_class}"

    def _run_hog(self, gray, detections, cfg, errors, images) -> dict[str, Any]:
        best, reason = self._hog_roi(detections, cfg, errors)
        bbox = None if best is None else (best["x1"], best["y1"], best["x2"], best["y2"])
        hog = _call("features", features.extract_hog, gray, cfg, bbox=bbox)
        images.update(hog_window=hog["window"], hog_visualization=hog["visualization"])
        return {
            "hog_source": HOG_SOURCE_PERSON if best else HOG_SOURCE_FULL,
            "hog_source_reason": reason,
            "hog_roi": list(hog["roi"]),
            "hog_roi_confidence": None if best is None else best["confidence"],
            "hog_padding": list(hog["padding"]),  # top, bottom, left, right
            "hog_descriptor_length": hog["shape"][0],
        }
