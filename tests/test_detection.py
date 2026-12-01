"""Detection tests (handbook T03, T04): Haar faces and YOLO objects on
assets/sample_image.jpg. Saves the annotated image to outputs/detection/ and prints counts.

Run:  python -m pytest tests/test_detection.py -v -s
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modules.object_detection as od  # noqa: E402
from config import Config  # noqa: E402
from modules.face_detection import FaceDetector  # noqa: E402
from modules.object_detection import ObjectDetector  # noqa: E402
from modules.preprocessing import preprocess  # noqa: E402
from utils.drawing import draw_detections, draw_faces  # noqa: E402

CFG = Config()
OUT = CFG.outputs_dir / "detection"
DET_KEYS = {"class_name", "confidence", "x1", "y1", "x2", "y2", "track_id"}
FACE_KEYS = {"x1", "y1", "x2", "y2"}


@pytest.fixture(scope="module")
def pre():
    img = cv2.imread(str(CFG.sample_image))
    assert img is not None
    return preprocess(img, CFG)


@pytest.fixture(scope="module")
def faces_detector() -> FaceDetector:
    return FaceDetector(CFG)


@pytest.fixture(scope="module")
def detector() -> ObjectDetector:
    return ObjectDetector(CFG)  # weights load once for the whole module


def _inside(box: dict, w: int, h: int) -> bool:
    return 0 <= box["x1"] < box["x2"] <= w and 0 <= box["y1"] < box["y2"] <= h


# --- T03 Haar faces ---------------------------------------------------------

def test_faces_on_sample(faces_detector, pre):
    gray = pre["gray"]
    before = gray.copy()
    faces = faces_detector.detect(gray)
    assert np.array_equal(gray, before)
    assert len(faces) >= 1, "sample_image.jpg has a frontal face"
    h, w = gray.shape
    for f in faces:
        assert set(f) == FACE_KEYS
        assert all(type(v) is int for v in f.values())
        assert _inside(f, w, h)
        bw, bh = f["x2"] - f["x1"], f["y2"] - f["y1"]
        assert bw >= CFG.haar_min_size[0] and bh >= CFG.haar_min_size[1]
    json.dumps(faces)


def test_face_classifier_empty_raises():
    with pytest.raises(RuntimeError, match="face_detection"):
        FaceDetector(replace(CFG, haar_cascade_file="does_not_exist.xml"))


def test_faces_reject_color_input(faces_detector, pre):
    with pytest.raises(ValueError, match="face_detection"):
        faces_detector.detect(pre["resized"])


def test_faces_disable_opencl_in_calling_thread(faces_detector, pre):
    # OpenCL in Haar deadlocks process exit on Windows once torch is loaded; the flag is
    # per-thread and Streamlit reruns in new threads, so detect() must set it each call.
    import threading

    seen = {}

    def run():
        cv2.ocl.setUseOpenCL(True)
        faces_detector.detect(pre["gray"])
        seen["use_opencl"] = cv2.ocl.useOpenCL()

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert seen["use_opencl"] is False


def test_faces_none_on_blank(faces_detector):
    assert faces_detector.detect(np.full((240, 320), 128, np.uint8)) == []


# --- T04 YOLO objects -------------------------------------------------------

def test_objects_on_sample(detector, pre):
    frame = pre["resized"]
    before = frame.copy()
    dets = detector.detect(frame)
    assert np.array_equal(frame, before)
    classes = {d["class_name"] for d in dets}
    assert "person" in classes and len(classes) >= 2, f"expected several classes, got {classes}"
    h, w = frame.shape[:2]
    confs = [d["confidence"] for d in dets]
    assert confs == sorted(confs, reverse=True)
    for d in dets:
        assert set(d) == DET_KEYS
        assert type(d["class_name"]) is str and type(d["confidence"]) is float
        assert all(type(d[k]) is int for k in ("x1", "y1", "x2", "y2"))
        assert d["track_id"] is None
        assert d["confidence"] >= CFG.yolo_conf
        assert _inside(d, w, h)
    json.dumps(dets)


def test_class_filter(detector, pre):
    dets = detector.detect(pre["resized"], replace(CFG, yolo_classes=["person"]))
    assert dets and {d["class_name"] for d in dets} == {"person"}
    with pytest.raises(ValueError, match="object_detection"):
        detector.detect(pre["resized"], replace(CFG, yolo_classes=["unicorn"]))


def test_confidence_threshold(detector, pre):
    low = detector.detect(pre["resized"], replace(CFG, yolo_conf=0.10))
    high = detector.detect(pre["resized"], replace(CFG, yolo_conf=0.80))
    assert len(high) <= len(low)
    assert all(d["confidence"] >= 0.80 for d in high)


def test_settings_passed_to_yolo(detector, pre, monkeypatch):
    seen = {}
    real = detector.model.predict

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(detector.model, "predict", spy)
    detector.detect(pre["resized"], replace(CFG, yolo_conf=0.5, yolo_iou=0.3, yolo_classes=["person", "laptop"]))
    assert seen["conf"] == 0.5 and seen["iou"] == 0.3
    assert seen["classes"] == [0, 63]  # COCO ids for person, laptop
    assert seen["device"] == detector.device


def test_weights_loaded_once(detector, pre, monkeypatch):
    model = detector.model
    import ultralytics

    def fail(*a, **k):
        raise AssertionError("YOLO weights reloaded during detect()")

    monkeypatch.setattr(ultralytics, "YOLO", fail)
    detector.detect(pre["resized"])
    detector.detect(pre["resized"])
    assert detector.model is model


def test_missing_weights_raise():
    with pytest.raises(FileNotFoundError, match="object_detection.*download_weights"):
        ObjectDetector(replace(CFG, yolo_weights=CFG.models_dir / "missing.pt"))


def test_missing_weights_download_failure_names_module(tmp_path, monkeypatch):
    import download_weights

    def offline(cfg=None):
        raise ConnectionError("no network")

    monkeypatch.setattr(download_weights, "ensure_weights", offline)
    with pytest.raises(FileNotFoundError, match=r"object_detection.*ConnectionError: no network.*download_weights"):
        ObjectDetector(replace(CFG, yolo_weights=tmp_path / "yolov8n.pt"))


def test_missing_weights_downloaded_on_first_use(tmp_path, pre):
    """Cloud deployment: models/ is not in the repository, so the weights download when YOLO loads."""
    target = tmp_path / "models" / "yolov8n.pt"
    try:
        detector = ObjectDetector(replace(CFG, yolo_weights=target))
    except FileNotFoundError as e:
        pytest.skip(f"no network for the weights download: {e}")
    assert target.is_file()
    assert detector.detect(pre["resized"]), "downloaded weights should detect objects on the sample image"


def test_rejects_gray_input(detector, pre):
    with pytest.raises(ValueError, match="object_detection"):
        detector.detect(pre["gray"])


# --- CPU fallback -----------------------------------------------------------

def test_device_resolution_without_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert od.resolve_device("auto") == ("cpu", None)
    assert od.resolve_device("cpu") == ("cpu", None)
    device, note = od.resolve_device("cuda:0")
    assert device == "cpu" and "not available" in note


def test_runtime_cuda_failure_falls_back_to_cpu(detector, pre, monkeypatch):
    real = detector.model.predict

    def flaky(*args, **kwargs):
        if kwargs.get("device") != "cpu":
            raise RuntimeError("CUDA error: device-side assert triggered")
        return real(*args, **kwargs)

    monkeypatch.setattr(detector.model, "predict", flaky)
    monkeypatch.setattr(detector, "device", "cuda:0")
    monkeypatch.setattr(detector, "device_note", None)  # restored after the test
    dets = detector.detect(pre["resized"])
    assert detector.device == "cpu" and "switched to CPU" in detector.device_note
    assert dets


# --- drawing + saved evidence -----------------------------------------------

def test_annotated_output(faces_detector, detector, pre):
    frame = pre["resized"]
    before = frame.copy()
    faces = faces_detector.detect(pre["gray"])
    dets = detector.detect(frame)

    boxed = draw_detections(frame, dets)
    annotated = draw_faces(boxed, faces)
    assert np.array_equal(frame, before), "drawing modified the input frame"
    assert annotated is not frame and annotated.shape == frame.shape
    f = faces[0]
    assert not np.array_equal(annotated[f["y1"], f["x1"]:f["x2"]], boxed[f["y1"], f["x1"]:f["x2"]])

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "sample_annotated.jpg"
    assert cv2.imwrite(str(path), annotated)
    (OUT / "sample_detections.json").write_text(
        json.dumps({"faces": faces, "detections": dets, "device": detector.device}, indent=2)
    )

    counts = Counter(d["class_name"] for d in dets)
    print(f"\nFaces: {len(faces)}")
    print(f"Objects: {len(dets)} -> " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))
    for d in dets:
        print(f"  {d['class_name']:<10} {d['confidence']:.2f}  ({d['x1']},{d['y1']})-({d['x2']},{d['y2']})")
    print(f"YOLO device: {detector.device}; saved {path.relative_to(CFG.project_root)}")
