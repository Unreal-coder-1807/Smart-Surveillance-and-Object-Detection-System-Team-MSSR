"""Shared configuration for the Smart Surveillance pipeline.

One Config instance is created by app.py and passed to pipeline.py; modules read
their settings from it rather than defining their own constants.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent

_WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
)


def find_tesseract() -> Optional[str]:
    """Return the tesseract executable path, or None if it is not installed.

    Order: TESSERACT_CMD env var, PATH, then the standard Windows install folders.
    """
    env = os.environ.get("TESSERACT_CMD")
    if env and Path(env).is_file():
        return env
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    for candidate in _WINDOWS_TESSERACT_PATHS:
        if Path(candidate).is_file():
            return candidate
    return None


@dataclass
class Config:
    # --- Paths -------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    assets_dir: Path = PROJECT_ROOT / "assets"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    screenshots_dir: Path = PROJECT_ROOT / "screenshots"
    models_dir: Path = PROJECT_ROOT / "models"
    sample_image: Path = PROJECT_ROOT / "assets" / "sample_image.jpg"
    sample_text_image: Path = PROJECT_ROOT / "assets" / "sample_text.jpg"
    sample_video: Path = PROJECT_ROOT / "assets" / "sample_video_2.mp4"

    # --- Preprocessing (resize keeps aspect ratio; all coordinates refer to the
    # resized frame) --------------------------------------------------------
    max_width: int = 960
    max_height: int = 720
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    blur_kernel: int = 5  # odd; Gaussian blur before Canny/threshold

    # --- Segmentation --------------------------------------------------------
    canny_low: int = 50
    canny_high: int = 150
    threshold_method: str = "adaptive"  # "adaptive" | "otsu" | "binary"
    binary_threshold: int = 127
    adaptive_block_size: int = 11  # odd, > 1
    adaptive_c: int = 2
    min_contour_area: int = 100

    # --- HOG (skimage.feature.hog) -------------------------------------------
    hog_window: tuple[int, int] = (64, 128)  # (width, height), Dalal-Triggs window
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (8, 8)
    hog_cells_per_block: tuple[int, int] = (2, 2)
    # ROI is letterboxed to the window's aspect ratio (centered) before resizing,
    # so shapes are not stretched. Pad pixels use this gray value.
    hog_pad_value: int = 0
    hog_roi_class: str = "person"  # YOLO class whose top-confidence box feeds HOG

    # --- Haar face detection -------------------------------------------------
    haar_cascade_file: str = "haarcascade_frontalface_default.xml"
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_size: tuple[int, int] = (30, 30)
    # Haar uses OpenCV's OpenCL path when available. On Windows with torch loaded that
    # deadlocks the process at exit (app/tests never terminate), so keep it off.
    opencv_use_opencl: bool = False
    # OpenCV worker threads. Ultralytics sets OpenCV to single-threaded on import; YOLO loading
    # restores this value (None = OpenCV's own default, i.e. all cores).
    opencv_threads: Optional[int] = None

    # --- YOLO object detection / tracking -----------------------------------
    yolo_weights: Path = PROJECT_ROOT / "models" / "yolov8n.pt"
    yolo_conf: float = 0.35
    yolo_iou: float = 0.45
    # COCO class names to keep; None keeps every class.
    yolo_classes: Optional[list[str]] = None
    # "auto" = CUDA if available else CPU; "cpu"; or "cuda"/"cuda:0"/"0" (falls back to CPU
    # when CUDA is unavailable or fails at inference time).
    yolo_device: str = "auto"
    tracker_config: str = "bytetrack.yaml"

    # --- Motion --------------------------------------------------------------
    motion_min_area: int = 500  # px^2 in the resized frame
    mog2_history: int = 500
    mog2_var_threshold: float = 16.0
    mog2_detect_shadows: bool = True
    morph_kernel: int = 5
    shadow_threshold: int = 200  # MOG2 marks shadows as 127; keep only pixels above this
    flow_step: int = 16  # arrow spacing for optical-flow visualisation
    flow_min_magnitude: float = 1.0  # px/frame; shorter vectors are not drawn
    flow_arrow_scale: float = 3.0  # arrow length multiplier for visibility
    # Flow is computed at this fraction of the displayed size, then scaled back
    # (vectors and grid) to displayed-frame coordinates. 0.5 is ~4x faster than 1.0.
    flow_scale: float = 0.5
    # Farneback parameters (OpenCV defaults commonly used for dense flow)
    flow_pyr_scale: float = 0.5
    flow_levels: int = 3
    flow_winsize: int = 15
    flow_iterations: int = 3
    flow_poly_n: int = 5
    flow_poly_sigma: float = 1.2

    # --- Video sampling ------------------------------------------------------
    frame_stride: int = 2  # process every Nth frame
    video_start_sec: float = 0.0  # skip to this point before processing
    max_frames: Optional[int] = 300  # cap per run so the demo stays responsive

    # --- OCR -----------------------------------------------------------------
    tesseract_cmd: Optional[str] = field(default_factory=find_tesseract)
    ocr_lang: str = "eng"
    ocr_psm: int = 6  # uniform block; read more confident words than 3 (auto) on the sample page
    # Upscale by up to ocr_upscale, but only until the long side reaches ocr_max_side:
    # small frames get the full factor, large photos little or none.
    ocr_upscale: float = 2.0
    ocr_max_side: int = 2000
    ocr_denoise: str = "nlmeans"  # "nlmeans" (best, ~1 s per photo) | "median" (fast) | "none"
    ocr_nlmeans_h: float = 10.0
    # Divide by a morphological-close background estimate before Otsu so shadows / page
    # curvature don't turn whole areas black. Kernel = this fraction of the long side.
    ocr_flatten_illumination: bool = True
    ocr_flatten_kernel_frac: float = 0.04
    ocr_min_conf: float = 50.0
    # Text is reported only if at least this fraction of the words Tesseract found reach
    # ocr_min_conf. Measured: text page 0.86; street photo 0.29; video frames 0.08-0.15 (junk).
    ocr_min_word_ratio: float = 0.5
    # Video: OCR runs on processed frames 0, N, 2N, ... (about 1-2 s per call), with a faster denoiser.
    ocr_every_n: int = 15
    ocr_video_denoise: str = "median"

    # --- Video overlays --------------------------------------------------------
    track_trail_len: int = 30  # box centres kept per track ID for the trail polyline
    video_sample_count: int = 3  # annotated sample frames returned/saved per video

    # --- Module toggles ------------------------------------------------------
    enable_preprocessing: bool = True
    enable_segmentation: bool = True
    enable_hog: bool = True
    enable_faces: bool = True
    enable_objects: bool = True
    enable_tracking: bool = True
    enable_motion: bool = True
    enable_optical_flow: bool = True
    enable_ocr: bool = True
    save_outputs: bool = True

    def ensure_dirs(self) -> None:
        for d in (self.outputs_dir, self.screenshots_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)
