"""Motion: MOG2 background subtraction (one instance per stream) and Farneback optical flow.

Handbook section 4.6. Never reset the background model per frame.

The two signals are different: background subtraction marks pixels that differ from the
learned background (foreground change); optical flow estimates apparent pixel motion
between consecutive frames. Both respond to camera movement, not only to moving objects.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from config import Config
from utils.drawing import draw_flow_arrows


class MotionAnalyzer:
    """Holds one MOG2 model and the previous gray frame for one video stream.

    Feed frames of ONE video in order via process(); call reset() before the next video.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        k = max(1, int(cfg.morph_kernel))
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.reset()

    def reset(self) -> None:
        """New background model and no previous frame. Call between videos only."""
        cfg = self.cfg
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history, varThreshold=cfg.mog2_var_threshold, detectShadows=cfg.mog2_detect_shadows
        )
        self.prev_gray: Optional[np.ndarray] = None
        self.frames_seen = 0

    def _validate(self, frame: np.ndarray, gray: np.ndarray) -> None:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"motion: expected a BGR frame (H, W, 3), got {getattr(frame, 'shape', type(frame))}")
        if gray is None or not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.shape != frame.shape[:2]:
            raise ValueError(
                f"motion: gray must be 2-D and match the frame size {frame.shape[:2]}, "
                f"got {getattr(gray, 'shape', type(gray))}"
            )
        if self.prev_gray is not None and self.prev_gray.shape != gray.shape:
            raise ValueError(
                f"motion: frame size changed from {self.prev_gray.shape} to {gray.shape}; "
                "call reset() before processing a different video"
            )

    def _foreground_mask(self, frame: np.ndarray) -> np.ndarray:
        fg = self.subtractor.apply(frame)  # learning rate: automatic (1/history once warmed up)
        # MOG2 marks shadows as 127; keep only confident foreground (255).
        _, mask = cv2.threshold(fg, self.cfg.shadow_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)   # remove speckle
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)  # fill small holes
        return mask

    def _regions(self, mask: np.ndarray) -> list[dict[str, int]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.cfg.motion_min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            regions.append({"x1": int(x), "y1": int(y), "x2": int(x + w), "y2": int(y + h), "area": int(area)})
        regions.sort(key=lambda r: r["area"], reverse=True)
        return regions

    def _flow(self, gray: np.ndarray) -> np.ndarray:
        """Dense Farneback flow (H, W, 2) in displayed-frame pixels per frame.

        Computed at cfg.flow_scale of the frame size for speed, then resized back and the
        vectors divided by the scale so they match displayed-frame coordinates.
        """
        c = self.cfg
        s = float(c.flow_scale)
        prev, cur = self.prev_gray, gray
        if 0 < s < 1:
            h, w = gray.shape
            small = (max(1, round(w * s)), max(1, round(h * s)))
            prev = cv2.resize(prev, small, interpolation=cv2.INTER_AREA)
            cur = cv2.resize(cur, small, interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(
            prev, cur, None, c.flow_pyr_scale, c.flow_levels, c.flow_winsize,
            c.flow_iterations, c.flow_poly_n, c.flow_poly_sigma, 0,
        )
        if 0 < s < 1:
            h, w = gray.shape
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / s
        return flow

    def process(self, frame: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
        """Update the background model with the next frame and compute flow against the previous one.

        Returns {motion_regions, mask, flow_vis, flow, is_first_frame, foreground_ratio, mean_flow}.
        On the first frame of a stream there is no background or previous frame yet, so
        motion_regions is empty, mask is all zeros, flow is None and flow_vis is a plain copy.
        Inputs are not modified.
        """
        self._validate(frame, gray)
        # Same reason as face_detection: OpenCL in OpenCV + torch can hang process exit on Windows.
        cv2.ocl.setUseOpenCL(self.cfg.opencv_use_opencl)

        is_first = self.frames_seen == 0
        mask = self._foreground_mask(frame)  # always feed MOG2 so the model learns from frame 0
        if is_first:
            mask = np.zeros_like(mask)
        regions = [] if is_first else self._regions(mask)

        if self.prev_gray is None or not self.cfg.enable_optical_flow:
            flow, flow_vis, mean_flow = None, frame.copy(), 0.0
        else:
            flow = self._flow(gray)
            flow_vis = draw_flow_arrows(frame, flow, self.cfg.flow_step, self.cfg.flow_min_magnitude,
                                        self.cfg.flow_arrow_scale)
            mean_flow = float(np.linalg.norm(flow, axis=2).mean())

        self.prev_gray = gray.copy()
        self.frames_seen += 1
        return {
            "motion_regions": regions,
            "mask": mask,
            "flow_vis": flow_vis,
            "flow": flow,
            "is_first_frame": is_first,
            "foreground_ratio": round(float(np.count_nonzero(mask)) / mask.size, 4),
            "mean_flow": round(mean_flow, 3),
        }
