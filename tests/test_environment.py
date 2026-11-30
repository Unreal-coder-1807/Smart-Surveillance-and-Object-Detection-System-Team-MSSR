"""Environment smoke tests: dependencies import, project modules import,
Tesseract is reachable and YOLO weights are cached.

Run:  python -m pytest tests -q   (or: python tests/test_environment.py)
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THIRD_PARTY = [
    "cv2", "numpy", "matplotlib", "sklearn", "skimage", "ultralytics", "lap",
    "pytesseract", "streamlit", "pandas", "imageio_ffmpeg", "docx",
]
PROJECT = [
    "config", "pipeline",
    "modules.preprocessing", "modules.segmentation", "modules.features",
    "modules.face_detection", "modules.object_detection", "modules.motion",
    "modules.tracking", "modules.ocr", "utils.drawing", "utils.io_utils",
]


def test_third_party_imports():
    for name in THIRD_PARTY:
        importlib.import_module(name)


def test_project_imports():
    for name in PROJECT:
        importlib.import_module(name)


def test_single_opencv_distribution():
    from importlib.metadata import PackageNotFoundError, version

    try:
        version("opencv-python-headless")
    except PackageNotFoundError:
        return
    raise AssertionError("opencv-python-headless is installed alongside opencv-python")


def test_haar_cascade_loads():
    import cv2
    from config import Config

    clf = cv2.CascadeClassifier(cv2.data.haarcascades + Config().haar_cascade_file)
    assert not clf.empty()


def test_tesseract_available():
    import pytesseract
    from config import Config

    cmd = Config().tesseract_cmd
    assert cmd, "Tesseract executable not found (see README: Tesseract install)"
    pytesseract.pytesseract.tesseract_cmd = cmd
    print("Tesseract", pytesseract.get_tesseract_version())


def test_yolo_weights_cached():
    from config import Config

    assert Config().yolo_weights.is_file(), "Run: python download_weights.py"


if __name__ == "__main__":
    for fn in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception as e:  # noqa: BLE001
            print("FAIL", fn.__name__, "-", e)
