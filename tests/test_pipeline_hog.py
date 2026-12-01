"""HOG ROI selection through the pipeline: YOLO runs first, the top-confidence person
box feeds HOG, and the crop is padded to the window aspect ratio. Falls back to the
padded full frame when YOLO is off or finds no person. Outputs go to outputs/pipeline_hog/.

Run:  python -m pytest tests/test_pipeline_hog.py -v
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402
from modules.features import extract_hog, pad_to_aspect  # noqa: E402
from modules.object_detection import best_of_class  # noqa: E402
from pipeline import HOG_SOURCE_FULL, HOG_SOURCE_PERSON, Pipeline  # noqa: E402
from utils.drawing import draw_detections  # noqa: E402

CFG = Config(enable_ocr=False)  # OCR is covered by test_pipeline.py; keeps these fast
OUT = CFG.outputs_dir / "pipeline_hog"
WIN_W, WIN_H = CFG.hog_window


def save(name: str, image: np.ndarray) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(OUT / name), image)


def run(pipe: Pipeline, image: np.ndarray, cfg: Config) -> dict:
    annotated, record, images = pipe.process_image(image, cfg)
    return {"annotated": annotated, "record": record, "images": images}


def padded_aspect(roi, padding) -> float:
    x1, y1, x2, y2 = roi
    top, bottom, left, right = padding
    return (x2 - x1 + left + right) / (y2 - y1 + top + bottom)


@pytest.fixture(scope="module")
def pipe() -> Pipeline:
    return Pipeline(CFG)


@pytest.fixture(scope="module")
def sample() -> np.ndarray:
    img = cv2.imread(str(CFG.sample_image))
    assert img is not None
    return img


# --- padding (unit) ---------------------------------------------------------

@pytest.mark.parametrize("h,w", [(100, 300), (300, 40), (128, 64), (7, 5)])
def test_pad_to_aspect_matches_window_and_keeps_content(h, w):
    img = np.full((h, w), 200, np.uint8)
    padded, (top, bottom, left, right) = pad_to_aspect(img, WIN_W, WIN_H, value=0)
    ph, pw = padded.shape
    assert ph >= h and pw >= w, "padding must never crop"
    assert abs(pw / ph - WIN_W / WIN_H) <= 1 / min(ph, pw) + 1e-9
    assert np.array_equal(padded[top:top + h, left:left + w], img), "content must be centered and unchanged"
    assert abs(top - bottom) <= 1 and abs(left - right) <= 1, "content must be centered"
    if top + bottom + left + right:
        assert padded[0, 0] == 0  # pad value


def test_extract_hog_pads_wide_roi_instead_of_stretching():
    gray = np.zeros((200, 400), np.uint8)
    cv2.circle(gray, (200, 100), 60, 255, -1)  # a circle must stay a circle
    out = extract_hog(gray, CFG, bbox=(100, 40, 300, 160))  # 200x120, wider than 1:2
    top, bottom, left, right = out["padding"]
    assert left == right == 0 and top > 0 and bottom > 0
    assert out["window"].shape == (WIN_H, WIN_W)
    # Measure the circle in the window: width and height must stay equal (not stretched 1:2).
    ys, xs = np.nonzero(out["window"] > 127)
    assert abs((np.ptp(xs) + 1) - (np.ptp(ys) + 1)) <= 2


# --- ROI selection (unit) ---------------------------------------------------

def test_best_of_class_picks_highest_confidence_person():
    dets = [
        {"class_name": "person", "confidence": 0.41, "x1": 0, "y1": 0, "x2": 5, "y2": 5, "track_id": None},
        {"class_name": "laptop", "confidence": 0.99, "x1": 0, "y1": 0, "x2": 5, "y2": 5, "track_id": None},
        {"class_name": "person", "confidence": 0.87, "x1": 1, "y1": 1, "x2": 9, "y2": 9, "track_id": None},
    ]
    assert best_of_class(dets, "person")["confidence"] == 0.87
    assert best_of_class(dets[1:2], "person") is None


# --- pipeline: person ROI case ----------------------------------------------

def test_pipeline_uses_top_person_box(pipe, sample):
    out = run(pipe, sample, CFG)
    rec, m = out["record"], out["record"]["metrics"]
    assert m["errors"] == {}
    persons = [d for d in rec["detections"] if d["class_name"] == "person"]
    assert persons, "sample_image.jpg should contain a person"
    top = max(persons, key=lambda d: d["confidence"])

    assert m["hog_source"] == HOG_SOURCE_PERSON
    assert m["hog_roi"] == [top["x1"], top["y1"], top["x2"], top["y2"]]
    assert m["hog_roi_confidence"] == top["confidence"]
    assert abs(padded_aspect(m["hog_roi"], m["hog_padding"]) - WIN_W / WIN_H) < 0.02
    assert out["images"]["hog_window"].shape == (WIN_H, WIN_W)
    json.dumps(rec)  # plain Python values only

    save("person_annotated.jpg", draw_detections(out["images"]["resized"], rec["detections"], m["hog_roi"]))
    save("person_hog_window.png", out["images"]["hog_window"])
    save("person_hog_visualization.png", out["images"]["hog_visualization"])


# --- pipeline: full-frame fallbacks -----------------------------------------

def _assert_full_frame(out, reason: str):
    rec, m = out["record"], out["record"]["metrics"]
    w, h = m["frame_size"]
    assert m["hog_source"] == HOG_SOURCE_FULL
    assert m["hog_source_reason"] == reason
    assert m["hog_roi"] == [0, 0, w, h]
    assert m["hog_roi_confidence"] is None
    top, bottom, left, right = m["hog_padding"]
    assert top + bottom > 0 and left == right == 0, "landscape frame must be padded top/bottom"
    assert abs(padded_aspect(m["hog_roi"], m["hog_padding"]) - WIN_W / WIN_H) < 0.02
    json.dumps(rec)


def test_pipeline_full_frame_when_yolo_off(pipe, sample):
    out = run(pipe, sample, replace(CFG, enable_objects=False))
    _assert_full_frame(out, "object detection disabled")
    assert out["record"]["detections"] == []
    save("yolo_off_hog_window.png", out["images"]["hog_window"])
    save("yolo_off_hog_visualization.png", out["images"]["hog_visualization"])


def test_pipeline_full_frame_when_no_person(pipe, sample):
    # YOLO runs but is restricted to non-person classes, so no person can be found.
    out = run(pipe, sample, replace(CFG, yolo_classes=["laptop", "book", "chair"]))
    assert out["record"]["detections"], "YOLO should still detect the other objects"
    _assert_full_frame(out, "no person detected")
    save("no_person_hog_window.png", out["images"]["hog_window"])


def test_pipeline_full_frame_on_blank_image(pipe):
    blank = np.full((480, 640, 3), 127, np.uint8)
    out = run(pipe, blank, CFG)
    assert out["record"]["detections"] == []
    _assert_full_frame(out, "no person detected")


def test_model_loaded_once(pipe, sample):
    first = pipe.detector
    run(pipe, sample, CFG)
    assert pipe.detector is first


def test_pipeline_does_not_modify_input(pipe, sample):
    before = sample.copy()
    run(pipe, sample, CFG)
    assert np.array_equal(sample, before)
