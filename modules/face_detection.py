"""Face detection: OpenCV Haar cascade (frontal face) via cv2.data.haarcascades.

Handbook section 4.4. Detects face-like regions only; this is NOT identity recognition.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import Config


class FaceDetector:
    """Haar cascade face detector. Create once per session; the XML loads in __init__."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cascade_path = Path(cv2.data.haarcascades) / cfg.haar_cascade_file
        self.classifier = cv2.CascadeClassifier(str(self.cascade_path))
        if self.classifier.empty():
            raise RuntimeError(f"face_detection: could not load Haar cascade {self.cascade_path}")

    def detect(self, gray: np.ndarray) -> list[dict[str, int]]:
        """Return [{x1, y1, x2, y2}] for face-like regions in a grayscale image (not modified)."""
        if gray is None or not isinstance(gray, np.ndarray) or gray.ndim != 2:
            raise ValueError(
                f"face_detection: expected a 2-D grayscale image, got {None if gray is None else getattr(gray, 'shape', type(gray))}"
            )
        cfg = self.cfg
        # OpenCV keeps this flag per thread and Streamlit reruns in new threads, so set it
        # on every call. See Config.opencv_use_opencl for why it defaults off.
        cv2.ocl.setUseOpenCL(cfg.opencv_use_opencl)
        boxes = self.classifier.detectMultiScale(
            gray,
            scaleFactor=cfg.haar_scale_factor,
            minNeighbors=cfg.haar_min_neighbors,
            minSize=tuple(cfg.haar_min_size),
        )
        faces = [
            {"x1": int(x), "y1": int(y), "x2": int(x + w), "y2": int(y + h)}
            for (x, y, w, h) in (boxes if len(boxes) else [])
        ]
        faces.sort(key=lambda f: (f["x2"] - f["x1"]) * (f["y2"] - f["y1"]), reverse=True)
        return faces
