"""Tracking: Ultralytics model.track(..., persist=True, tracker="bytetrack.yaml") across sequential frames.

Handbook section 4.7. Tracking state lives for one video stream; still images are not tracked.
The tracker owns its own YOLO instance (separate from ObjectDetector) so per-frame
detection on images never disturbs a video's tracking state. Call reset() between videos.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from config import Config
from modules.object_detection import YoloBase


class ObjectTracker(YoloBase):
    """ByteTrack over YOLO detections. Feed frames of ONE video in order; reset() before the next."""

    module = "tracking"

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self.frames_tracked = 0

    def _track(self, frame: np.ndarray, cfg: Config):
        return self.model.track(
            frame,
            persist=True,
            tracker=cfg.tracker_config,
            conf=cfg.yolo_conf,
            iou=cfg.yolo_iou,
            classes=self.class_ids(cfg.yolo_classes),
            device=self.device,
            verbose=False,
        )[0]

    def track(self, frame: np.ndarray, cfg: Optional[Config] = None) -> list[dict[str, Any]]:
        """Detect and track objects in the next frame of the current video (frame not modified).

        Returns detection dicts sorted by confidence; track_id is an int, or None when ByteTrack
        has not (yet) confirmed a track for that box.
        """
        cfg = cfg or self.cfg
        self._check_frame(frame)
        result = self._run(lambda: self._track(frame, cfg))
        self.frames_tracked += 1
        return self._to_records(result)

    def reset(self) -> None:
        """Clear all tracks and restart IDs at 1. Call between videos, never between frames."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()
        self.frames_tracked = 0
