"""Pipeline orchestration: calls the modules in order and builds per-frame records.

Every record follows the shared data contract (handbook section 3.2) and holds
plain Python values only, so it can be written straight to JSON/CSV.

Per frame: preprocessing -> segmentation -> face_detection -> object_detection (images) or
tracking (videos) -> features (HOG) -> motion (videos) -> ocr.
YOLO runs before HOG so HOG can use the top-confidence person box as its ROI.
Only a preprocessing failure stops a frame; any other module failure is stored in
record["metrics"]["errors"][module] and the remaining modules still run.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from config import Config
from modules import features, object_detection, preprocessing, segmentation
from modules.face_detection import FaceDetector
from modules.motion import MotionAnalyzer
from modules.object_detection import ObjectDetector
from modules.ocr import OCRReader
from modules.tracking import ObjectTracker
from utils import io_utils
from utils.drawing import (draw_detections, draw_faces, draw_hud, draw_motion_regions, draw_ocr_boxes,
                           draw_tracks)

HOG_SOURCE_PERSON = "person_roi"
HOG_SOURCE_FULL = "full_frame"

ProgressCallback = Callable[[int, int, dict], None]


def empty_frame_record(frame_index: int = 0, timestamp_sec: Optional[float] = None) -> dict[str, Any]:
    """Return a per-frame record with every contract field present."""
    return {
        "frame_index": int(frame_index),
        "timestamp_sec": None if timestamp_sec is None else float(timestamp_sec),
        "detections": [],      # {class_name, confidence, x1, y1, x2, y2, track_id}
        "faces": [],           # {x1, y1, x2, y2}
        "motion_regions": [],  # {x1, y1, x2, y2, area}
        "ocr_text": "",
        "metrics": {},         # e.g. processing_ms, fps, counts, hog_source, ocr_words, errors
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
    except ModuleError:
        raise
    except Exception as e:  # noqa: BLE001 - re-raised with the module name
        raise ModuleError(module, e) from e


def scale_ocr_boxes(boxes: list[dict], scale: float, width: int, height: int) -> list[dict]:
    """Map OCR word boxes from the original image to the resized (displayed) frame."""
    out = []
    for b in boxes:
        x1, y1 = max(0, math.floor(b["x1"] * scale)), max(0, math.floor(b["y1"] * scale))
        x2, y2 = min(width, math.ceil(b["x2"] * scale)), min(height, math.ceil(b["y2"] * scale))
        if x2 > x1 and y2 > y1:
            out.append({**b, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


def _even(frame: np.ndarray) -> np.ndarray:
    """Drop a trailing row/column if needed: H.264 (yuv420p) needs even frame sizes."""
    h, w = frame.shape[:2]
    return frame[: h - h % 2, : w - w % 2]


class Pipeline:
    """Holds the loaded models. Create once per session; per-run Config may be passed to each call.

    Models (YOLO detector, YOLO tracker, Haar cascade, Tesseract) load lazily on first use and are
    reused. Motion and tracking state are created/reset at the start of every process_video call.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        cfg.ensure_dirs()
        self._detector: Optional[ObjectDetector] = None
        self._tracker: Optional[ObjectTracker] = None
        self._faces: Optional[FaceDetector] = None
        self._ocr: Optional[OCRReader] = None
        self.last_video_summary: Optional[dict[str, Any]] = None

    # --- models (loaded once) ------------------------------------------------------

    @property
    def detector(self) -> ObjectDetector:
        if self._detector is None:
            self._detector = _call("object_detection", ObjectDetector, self.cfg)
        return self._detector

    @property
    def tracker(self) -> ObjectTracker:
        if self._tracker is None:
            self._tracker = _call("tracking", ObjectTracker, self.cfg)
        return self._tracker

    @property
    def face_detector(self) -> FaceDetector:
        if self._faces is None:
            self._faces = _call("face_detection", FaceDetector, self.cfg)
        return self._faces

    @property
    def ocr(self) -> OCRReader:
        if self._ocr is None:
            self._ocr = _call("ocr", OCRReader, self.cfg)
        return self._ocr

    def warmup(self) -> None:
        """Load the models and run one blank YOLO inference so the first real frame isn't ~4 s slow."""
        self.face_detector
        blank = np.zeros((self.cfg.max_height, self.cfg.max_width, 3), np.uint8)
        _call("object_detection", self.detector.detect, blank)

    # --- one frame -------------------------------------------------------------------

    def _analyze(
        self,
        raw: np.ndarray,
        cfg: Config,
        frame_index: int = 0,
        timestamp_sec: Optional[float] = None,
        motion: Optional[MotionAnalyzer] = None,
        track: bool = False,
        run_ocr: bool = True,
        ocr_denoise: Optional[str] = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Run the enabled modules on one BGR frame (not modified). Returns (record, images).

        Raises ModuleError only for preprocessing; other failures go to metrics["errors"].
        """
        t0 = time.perf_counter()
        record = empty_frame_record(frame_index, timestamp_sec)
        metrics = record["metrics"]
        errors: dict[str, str] = {}
        images: dict[str, np.ndarray] = {}
        timings: dict[str, float] = {}

        def guarded(step: str, fn: Callable[[], None]) -> None:
            t = time.perf_counter()
            try:
                fn()
            except ModuleError as e:
                errors[e.module] = str(e)
            timings[step] = round((time.perf_counter() - t) * 1000, 1)

        pre = _call("preprocessing", preprocessing.preprocess, raw, cfg)
        timings["preprocessing"] = round((time.perf_counter() - t0) * 1000, 1)
        frame, gray = pre["resized"], pre["gray"]
        images.update(resized=frame, gray=gray, enhanced=pre["enhanced"])
        metrics["scale"] = pre["scale"]
        metrics["frame_size"] = [int(frame.shape[1]), int(frame.shape[0])]

        if cfg.enable_segmentation:
            def run_segmentation():
                seg = _call("segmentation", segmentation.segment, gray, frame, cfg)
                images.update(edges=seg["edges"], mask=seg["mask"], contours=seg["contours_image"])
                metrics["contour_count"] = seg["contour_count"]
            guarded("segmentation", run_segmentation)

        if cfg.enable_faces:
            def run_faces():
                record["faces"] = _call("face_detection", self.face_detector.detect, gray)
            guarded("face_detection", run_faces)
        metrics["face_count"] = len(record["faces"])

        if cfg.enable_objects:
            if track and cfg.enable_tracking:
                def run_yolo():
                    tracker = self.tracker
                    record["detections"] = _call("tracking", tracker.track, frame, cfg)
                    metrics["yolo_device"] = tracker.device
            else:
                def run_yolo():
                    detector = self.detector
                    record["detections"] = _call("object_detection", detector.detect, frame, cfg)
                    metrics["yolo_device"] = detector.device
                    if detector.device_note:
                        metrics["yolo_device_note"] = detector.device_note
            guarded("tracking" if track and cfg.enable_tracking else "object_detection", run_yolo)
        metrics["object_count"] = len(record["detections"])

        if cfg.enable_hog:
            guarded("features", lambda: metrics.update(self._run_hog(gray, record["detections"], cfg, errors, images)))

        if motion is not None and cfg.enable_motion:
            def run_motion():
                m = _call("motion", motion.process, frame, gray)
                record["motion_regions"] = m["motion_regions"]
                images.update(motion_mask=m["mask"], flow_vis=m["flow_vis"])
                metrics.update(foreground_ratio=m["foreground_ratio"], mean_flow=m["mean_flow"],
                               motion_detected=bool(m["motion_regions"]))
            guarded("motion", run_motion)
        metrics["motion_region_count"] = len(record["motion_regions"])

        metrics["ocr_ran"] = False
        if cfg.enable_ocr and run_ocr:
            def run_ocr_():
                # OCR the original-resolution frame (small text survives far better), then map
                # word boxes into the displayed frame like every other overlay.
                res = _call("ocr", self.ocr.read, raw, ocr_denoise)
                h, w = frame.shape[:2]
                record["ocr_text"] = res["text"]
                metrics.update(ocr_ran=True, ocr_accepted=res["accepted"], ocr_word_ratio=res["word_ratio"],
                               ocr_word_count=len(res["boxes"]), ocr_mean_confidence=res["mean_confidence"],
                               ocr_words=scale_ocr_boxes(res["boxes"], pre["scale"], w, h))
                images["ocr_binary"] = res["processed"]
            guarded("ocr", run_ocr_)

        ms = (time.perf_counter() - t0) * 1000
        metrics["processing_ms"] = round(ms, 1)
        metrics["fps"] = round(1000 / ms, 2) if ms > 0 else None
        metrics["timings_ms"] = timings
        metrics["errors"] = errors
        return record, images

    @staticmethod
    def _hog_roi(detections: list[dict], cfg: Config, errors: dict[str, str]) -> tuple[Optional[dict], str]:
        """Pick the HOG ROI detection and say why. Returns (detection or None, reason)."""
        if not cfg.enable_objects:
            return None, "object detection disabled"
        if "object_detection" in errors or "tracking" in errors:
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

    # --- overlays ----------------------------------------------------------------------

    @staticmethod
    def annotate(frame: np.ndarray, record: dict, trails: Optional[dict] = None, hud: Optional[str] = None,
                 show_hog_roi: bool = True) -> np.ndarray:
        """Compose all overlays on a copy of the displayed frame.

        Order (bottom to top): motion regions, objects (tracks with trails for video), faces,
        OCR words, status bar.
        """
        m = record["metrics"]
        out = draw_motion_regions(frame, record["motion_regions"])
        if trails is not None:
            out = draw_tracks(out, record["detections"], trails)
        else:
            hog_box = m.get("hog_roi") if show_hog_roi and m.get("hog_source") == HOG_SOURCE_PERSON else None
            out = draw_detections(out, record["detections"], hog_box)
        out = draw_faces(out, record["faces"])
        if m.get("ocr_words"):
            out = draw_ocr_boxes(out, m["ocr_words"])
        if hud:
            out = draw_hud(out, hud)
        return out

    # --- still image -------------------------------------------------------------------

    def process_image(
        self, image: np.ndarray, cfg: Optional[Config] = None, out_dir: Optional[str | Path] = None
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
        """Run preprocessing, segmentation, Haar, YOLO, HOG and OCR (per toggles) on one BGR image.

        Returns (annotated, record, images); `annotated` and every image are BGR/gray arrays in
        the resized frame. With `out_dir`, saves annotated.jpg, intermediate images,
        records.json, frames.csv and detections.csv there and lists them in record["artifacts"].
        Raises ModuleError only if preprocessing (invalid input) fails.
        """
        cfg = cfg or self.cfg
        record, images = self._analyze(image, cfg)
        annotated = self.annotate(images["resized"], record)
        images["annotated"] = annotated
        if out_dir is not None:
            self._save_image_outputs(record, images, Path(out_dir))
        return annotated, record, images

    def _save_image_outputs(self, record: dict, images: dict, out_dir: Path) -> None:
        errors = record["metrics"]["errors"]
        try:
            arts = record["artifacts"]
            for name, ext in (("annotated", "jpg"), ("enhanced", "png"), ("edges", "png"), ("mask", "png"),
                              ("contours", "jpg"), ("hog_visualization", "png"), ("ocr_binary", "png")):
                if name in images:
                    arts[name] = _call("io_utils", io_utils.save_image, images[name], out_dir / f"{name}.{ext}")
            arts.update(records_json=str(out_dir / "records.json"), frames_csv=str(out_dir / "frames.csv"),
                        detections_csv=str(out_dir / "detections.csv"))
            if record["ocr_text"]:
                arts["ocr_text"] = str(out_dir / "ocr_text.txt")
                (out_dir / "ocr_text.txt").write_text(record["ocr_text"], encoding="utf-8")
            _call("io_utils", io_utils.save_results, [record], out_dir)
        except ModuleError as e:
            errors[e.module] = str(e)
        except OSError as e:
            errors["io_utils"] = str(ModuleError("io_utils", e))

    # --- video --------------------------------------------------------------------------

    def process_video(
        self,
        path: str | Path,
        out_dir: str | Path,
        progress_cb: Optional[ProgressCallback] = None,
        cfg: Optional[Config] = None,
        preview_cb: Optional[Callable[[np.ndarray, dict], None]] = None,
    ) -> tuple[Optional[str], list[dict[str, Any]], dict[str, np.ndarray]]:
        """Process every cfg.frame_stride-th frame of a video (from cfg.video_start_sec, at most
        cfg.max_frames) with all image modules plus tracking and motion; OCR on every
        cfg.ocr_every_n-th processed frame.

        Motion (new MOG2 + flow state) and tracking (IDs restart at 1) are reset for each call.
        Writes to out_dir: annotated.mp4 (H.264 via imageio-ffmpeg, at the effective sampled
        frame rate), records.json, frames.csv, detections.csv, summary.json and samples/*.jpg.
        progress_cb(done, total_estimate, record) is called after each processed frame;
        preview_cb(annotated_bgr, record) too, for a live preview (callers should throttle display).
        Sample frames also keep their preprocessing, segmentation and HOG images.

        Returns (annotated video path or None if writing failed, records, sample_images).
        The run summary is also kept in self.last_video_summary.
        Raises ModuleError("io_utils") if the video cannot be opened.
        """
        cfg = cfg or self.cfg
        path, out_dir = Path(path), Path(out_dir)
        t_start = time.perf_counter()
        info = _call("io_utils", io_utils.video_info, path)
        out_dir.mkdir(parents=True, exist_ok=True)

        stride = max(1, int(cfg.frame_stride))
        start_frame = int(round(cfg.video_start_sec * info["fps"]))
        total = max(0, math.ceil((info["frame_count"] - start_frame) / stride))
        if cfg.max_frames is not None:
            total = min(total, int(cfg.max_frames))
        sample_at = self._sample_positions(total, cfg.video_sample_count)

        # Fresh per-stream state: never reuse background/flow/track state across videos.
        run_errors: dict[str, str] = {}
        motion: Optional[MotionAnalyzer] = None
        if cfg.enable_motion:
            try:
                motion = _call("motion", MotionAnalyzer, cfg)
            except ModuleError as e:
                run_errors[e.module] = str(e)
        if cfg.enable_objects and cfg.enable_tracking:
            try:
                _call("tracking", self.tracker.reset)
            except ModuleError as e:
                run_errors[e.module] = str(e)

        video_path: Optional[Path] = out_dir / "annotated.mp4"
        writer = io_utils.VideoWriter(video_path, info["fps"] / stride)
        records: list[dict[str, Any]] = []
        sample_images: dict[str, np.ndarray] = {}
        trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
        frames = io_utils.iter_video_frames(path, stride, cfg.max_frames, cfg.video_start_sec)
        try:
            for n, (index, ts, raw) in enumerate(frames):
                try:
                    record, images = self._analyze(
                        raw, cfg, index, ts, motion=motion, track=True,
                        run_ocr=n % max(1, int(cfg.ocr_every_n)) == 0, ocr_denoise=cfg.ocr_video_denoise,
                    )
                except ModuleError as e:  # unreadable frame: record it and move on
                    record, images = empty_frame_record(index, ts), {}
                    record["metrics"]["errors"] = {e.module: str(e)}
                records.append(record)
                if progress_cb is not None:
                    progress_cb(n + 1, max(total, n + 1), record)
                if "resized" not in images:
                    continue

                live = self._update_trails(trails, record["detections"], cfg.track_trail_len)
                m = record["metrics"]
                hud = (f"frame {index}  t={ts:.1f}s  objects {m['object_count']}  faces {m['face_count']}  "
                       f"motion {m['motion_region_count']}  {m['fps'] or 0:.1f} fps"
                       + ("  +OCR" if m["ocr_ran"] else ""))
                annotated = self.annotate(images["resized"], record, trails=live, hud=hud)

                if writer is not None:
                    try:
                        _call("io_utils", writer.write, _even(annotated))
                    except ModuleError as e:
                        run_errors["video_writer"] = str(e)
                        m["errors"]["io_utils"] = str(e)
                        writer.close()
                        writer, video_path = None, None
                if n in sample_at:
                    self._keep_sample(record, images, annotated, out_dir, sample_images)
                if preview_cb is not None:
                    preview_cb(annotated, record)
        finally:
            if writer is not None:
                writer.close()
        if video_path is not None and writer is not None and writer.frames_written == 0:
            video_path = None

        elapsed = time.perf_counter() - t_start
        summary = self._video_summary(path, info, cfg, records, elapsed, run_errors, video_path)
        summary["outputs"] = io_utils.save_results(records, out_dir, summary)
        io_utils.save_json(summary, out_dir / "summary.json")  # again, now listing its own outputs
        self.last_video_summary = summary
        return (None if video_path is None else str(video_path)), records, sample_images

    @staticmethod
    def _sample_positions(total: int, count: int) -> set[int]:
        """Processed-frame positions to keep as samples, evenly spread over the interior of the run.

        Not the first frames: MOG2 needs a few frames to learn the background (measured: 0%
        foreground for the first 5 processed frames), so an early sample shows an empty mask.
        """
        if total <= 0 or count <= 0:
            return set()
        return {min(total - 1, round(k * total / (count + 1))) for k in range(1, count + 1)}

    @staticmethod
    def _update_trails(trails: dict, detections: list[dict], length: int) -> dict[int, list[tuple[int, int]]]:
        """Append box centres per track ID; return trails of the IDs visible in this frame."""
        live = {}
        for d in detections:
            tid = d.get("track_id")
            if tid is None:
                continue
            trails[tid].append(((d["x1"] + d["x2"]) // 2, (d["y1"] + d["y2"]) // 2))
            del trails[tid][:-length]
            live[tid] = trails[tid]
        return live

    @staticmethod
    def _keep_sample(record: dict, images: dict, annotated: np.ndarray, out_dir: Path, samples: dict) -> None:
        tag = f"frame_{record['frame_index']:06d}"
        picks = {"annotated": annotated, "motion_mask": images.get("motion_mask"), "flow": images.get("flow_vis"),
                 "resized": images.get("resized"), "gray": images.get("gray"), "enhanced": images.get("enhanced"),
                 "edges": images.get("edges"), "threshold_mask": images.get("mask"),
                 "contours": images.get("contours"), "hog_window": images.get("hog_window"),
                 "hog_visualization": images.get("hog_visualization")}
        for name, img in picks.items():
            if img is None:
                continue
            samples[f"{tag}_{name}"] = img
            ext = "png" if img.ndim == 2 else "jpg"  # masks/edges stay lossless
            try:
                record["artifacts"][name] = _call("io_utils", io_utils.save_image, img,
                                                  out_dir / "samples" / f"{tag}_{name}.{ext}")
            except ModuleError as e:
                record["metrics"]["errors"]["io_utils"] = str(e)

    @staticmethod
    def _video_summary(path, info, cfg, records, elapsed, run_errors, video_path) -> dict[str, Any]:
        track_frames: dict[int, int] = defaultdict(int)
        error_counts: dict[str, int] = defaultdict(int)
        for r in records:
            for d in r["detections"]:
                if d.get("track_id") is not None:
                    track_frames[d["track_id"]] += 1
            for module in r["metrics"].get("errors", {}):
                error_counts[module] += 1
        ocr_records = [r for r in records if r["metrics"].get("ocr_ran")]
        times = [r["metrics"]["processing_ms"] for r in records if "processing_ms" in r["metrics"]]
        steps: dict[str, list[float]] = defaultdict(list)
        for r in records:
            for step, ms in r["metrics"].get("timings_ms", {}).items():
                steps[step].append(ms)
        stride = max(1, int(cfg.frame_stride))
        return {
            "video": str(path),
            "video_info": info,
            "settings": {"frame_stride": stride, "video_start_sec": cfg.video_start_sec,
                         "max_frames": cfg.max_frames, "ocr_every_n": cfg.ocr_every_n,
                         "ocr_video_denoise": cfg.ocr_video_denoise, "max_size": [cfg.max_width, cfg.max_height],
                         "tracking": bool(cfg.enable_objects and cfg.enable_tracking),
                         "motion": cfg.enable_motion, "optical_flow": cfg.enable_optical_flow},
            "frames_processed": len(records),
            "elapsed_sec": round(elapsed, 2),
            "processing_fps": round(len(records) / elapsed, 2) if elapsed > 0 else None,
            "mean_frame_ms": round(float(np.mean(times)), 1) if times else None,
            # Per module, averaged over the frames it ran on (OCR: only the sampled frames).
            "mean_module_ms": {k: round(float(np.mean(v)), 1) for k, v in steps.items()},
            "output_fps": round(info["fps"] / stride, 3),
            "unique_track_ids": len(track_frames),
            "longest_track_frames": max(track_frames.values(), default=0),
            "frames_with_motion": sum(1 for r in records if r["motion_regions"]),
            "ocr_frames": len(ocr_records),
            "ocr_frames_with_text": sum(1 for r in ocr_records if r["ocr_text"]),
            "error_counts": dict(error_counts),
            "run_errors": run_errors,
            "annotated_video": None if video_path is None else str(video_path),
        }
