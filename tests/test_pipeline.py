"""End-to-end pipeline tests on the sample inputs.

- process_image on assets/sample_image.jpg (all modules) and assets/sample_text.jpg (OCR).
- process_video on assets/sample_video_2.mp4 (motion, tracking, stride, sampled OCR, H.264),
  then assets/sample_video.mp4 to show state is reset between videos.
- Module failures are isolated and named; JSON/CSV results are written and readable.

Outputs go to outputs/pipeline/. Run:  python -m pytest tests/test_pipeline.py -v -s
"""

from __future__ import annotations

import csv
import json
import struct
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline as pipeline_module  # noqa: E402
from config import Config  # noqa: E402
from pipeline import ModuleError, Pipeline  # noqa: E402

CFG = Config()
OUT = CFG.outputs_dir / "pipeline"
RECORD_KEYS = {"frame_index", "timestamp_sec", "detections", "faces", "motion_regions", "ocr_text",
               "metrics", "artifacts"}
IMAGE_STEPS = {"preprocessing", "segmentation", "face_detection", "object_detection", "features", "ocr"}
VIDEO_STEPS = {"preprocessing", "segmentation", "face_detection", "tracking", "features", "motion"}
# Video run: 40 processed frames of the fixed-camera clip from 17 s, OCR every 10th processed frame.
VIDEO_CFG = replace(CFG, video_start_sec=17.0, max_frames=40, frame_stride=2, ocr_every_n=10)


def assert_plain(value, path="record"):
    """Records must hold plain Python values only (no numpy scalars/arrays)."""
    if isinstance(value, dict):
        for k, v in value.items():
            assert type(k) is str, f"{path}: key {k!r}"
            assert_plain(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            assert_plain(v, f"{path}[{i}]")
    else:
        assert value is None or type(value) in (str, int, float, bool), f"{path}: {type(value).__name__}"


def assert_record(rec: dict, width: int, height: int) -> None:
    assert set(rec) == RECORD_KEYS
    assert_plain(rec)
    json.dumps(rec)
    for box in rec["detections"] + rec["faces"] + rec["motion_regions"] + rec["metrics"].get("ocr_words", []):
        assert 0 <= box["x1"] < box["x2"] <= width and 0 <= box["y1"] < box["y2"] <= height, box


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def pipe() -> Pipeline:
    p = Pipeline(CFG)
    p.warmup()
    return p


@pytest.fixture(scope="module")
def sample_image() -> np.ndarray:
    img = cv2.imread(str(CFG.sample_image))
    assert img is not None
    return img


@pytest.fixture(scope="module")
def image_run(pipe, sample_image):
    before = sample_image.copy()
    out = pipe.process_image(sample_image, out_dir=OUT / "image")
    assert np.array_equal(sample_image, before), "process_image modified the input"
    return out


@pytest.fixture(scope="module")
def text_run(pipe):
    img = cv2.imread(str(CFG.sample_text_image))
    return pipe.process_image(img, out_dir=OUT / "text")


@pytest.fixture(scope="module")
def video_run(pipe):
    calls = []
    out = pipe.process_video(CFG.sample_video, OUT / "video", progress_cb=lambda *a: calls.append(a), cfg=VIDEO_CFG)
    return out, calls, pipe.last_video_summary


# --- still image ----------------------------------------------------------------------

def test_image_all_modules_run(image_run):
    annotated, rec, images = image_run
    m = rec["metrics"]
    assert m["errors"] == {}
    assert set(m["timings_ms"]) == IMAGE_STEPS
    w, h = m["frame_size"]
    assert annotated.shape == (h, w, 3) == images["resized"].shape
    assert not np.array_equal(annotated, images["resized"]), "overlays should be drawn"
    assert rec["frame_index"] == 0 and rec["timestamp_sec"] is None and rec["motion_regions"] == []
    assert len(rec["detections"]) >= 2 and m["object_count"] == len(rec["detections"])
    assert all(d["track_id"] is None for d in rec["detections"]), "still images are not tracked"
    assert m["face_count"] == len(rec["faces"]) >= 1
    assert m["hog_source"] == pipeline_module.HOG_SOURCE_PERSON
    assert m["ocr_ran"] is True
    assert_record(rec, w, h)
    print(f"\nsample_image: {m['object_count']} objects, {m['face_count']} faces, "
          f"{m['processing_ms']:.0f} ms, timings {m['timings_ms']}")


def test_image_without_text_reports_no_ocr_text(image_run):
    # A street scene: Tesseract reads edges as junk; the pipeline must not present it as text.
    _, rec, _ = image_run
    m = rec["metrics"]
    assert rec["ocr_text"] == "" and m["ocr_accepted"] is False and m["ocr_words"] == []
    assert m["ocr_word_ratio"] < CFG.ocr_min_word_ratio


def test_text_image_ocr_in_displayed_coordinates(text_run):
    annotated, rec, images = text_run
    m = rec["metrics"]
    assert m["errors"] == {} and m["ocr_accepted"] is True
    flat = " ".join(rec["ocr_text"].lower().split())
    assert "steepest descent" in flat and "when given by the gradient" in flat
    assert "\n" in rec["ocr_text"], "line breaks preserved"
    assert m["ocr_word_count"] == len(m["ocr_words"]) >= 100
    w, h = m["frame_size"]
    assert m["scale"] < 1, "the text photo is downsized for display"
    assert_record(rec, w, h)  # OCR words scaled into the 540x720 displayed frame
    # Word boxes should land on dark ink in the displayed frame.
    gray = cv2.cvtColor(images["resized"], cv2.COLOR_BGR2GRAY)
    inside = [gray[b["y1"]:b["y2"], b["x1"]:b["x2"]].min() for b in m["ocr_words"]]
    assert np.median(inside) < 100
    print(f"\nsample_text: {m['ocr_word_count']} words, mean conf {m['ocr_mean_confidence']}, "
          f"ratio {m['ocr_word_ratio']}, OCR {m['timings_ms']['ocr']:.0f} ms")


def test_image_outputs_saved(image_run):
    _, rec, _ = image_run
    arts = rec["artifacts"]
    for name in ("annotated", "edges", "mask", "records_json", "frames_csv", "detections_csv"):
        assert Path(arts[name]).is_file(), name
    saved = json.loads(Path(arts["records_json"]).read_text(encoding="utf-8"))
    assert saved == [rec]
    frames = read_csv(arts["frames_csv"])
    assert len(frames) == 1 and int(frames[0]["object_count"]) == len(rec["detections"])
    boxes = read_csv(arts["detections_csv"])
    assert [b["kind"] for b in boxes].count("object") == len(rec["detections"])
    assert [b["kind"] for b in boxes].count("face") == len(rec["faces"])
    assert cv2.imread(arts["annotated"]).shape == tuple(rec["metrics"]["frame_size"][::-1]) + (3,)


def test_image_toggles_off(pipe, sample_image):
    cfg = replace(CFG, enable_segmentation=False, enable_faces=False, enable_objects=False,
                  enable_hog=False, enable_ocr=False)
    annotated, rec, images = pipe.process_image(sample_image, cfg)
    m = rec["metrics"]
    assert set(m["timings_ms"]) == {"preprocessing"} and m["errors"] == {}
    assert rec["detections"] == rec["faces"] == [] and rec["ocr_text"] == "" and m["ocr_ran"] is False
    assert np.array_equal(annotated, images["resized"]), "nothing to draw"


class Boom:
    """Stands in for a loaded model whose every call fails."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise RuntimeError("boom")
        return fail


@pytest.mark.parametrize("attr,module", [("_faces", "face_detection"), ("_detector", "object_detection"),
                                         ("_ocr", "ocr")])
def test_image_module_failure_is_isolated(pipe, sample_image, monkeypatch, attr, module):
    monkeypatch.setattr(pipe, attr, Boom())
    annotated, rec, _ = pipe.process_image(sample_image, out_dir=OUT / f"fail_{module}")
    errors = rec["metrics"]["errors"]
    assert errors == {module: f"[{module}] RuntimeError: boom"}
    assert set(rec["metrics"]["timings_ms"]) == IMAGE_STEPS, "every other module still ran"
    if module != "object_detection":
        assert rec["detections"]
    if module != "face_detection":
        assert rec["faces"]
    assert annotated is not None and Path(rec["artifacts"]["records_json"]).is_file()
    saved = read_csv(rec["artifacts"]["frames_csv"])
    assert f"[{module}]" in saved[0]["errors"]


def test_image_invalid_input_names_module(pipe):
    with pytest.raises(ModuleError, match=r"^\[preprocessing\]"):
        pipe.process_image(None)


# --- video -------------------------------------------------------------------------

def test_video_records_and_stride(video_run):
    (video_path, records, _), calls, summary = video_run
    assert len(records) == VIDEO_CFG.max_frames == summary["frames_processed"]
    start = round(VIDEO_CFG.video_start_sec * summary["video_info"]["fps"])
    assert [r["frame_index"] for r in records] == list(range(start, start + 2 * len(records), 2))
    ts = [r["timestamp_sec"] for r in records]
    assert ts == sorted(ts) and ts[0] == pytest.approx(VIDEO_CFG.video_start_sec, abs=0.05)
    w, h = records[0]["metrics"]["frame_size"]
    for r in records:
        assert r["metrics"]["errors"] == {}
        assert VIDEO_STEPS <= set(r["metrics"]["timings_ms"])
        assert_record(r, w, h)
    assert [c[0] for c in calls] == list(range(1, len(records) + 1)), "progress after every frame"
    assert all(c[1] >= c[0] for c in calls)


def test_video_motion_and_tracking(video_run):
    (_, records, _), _, summary = video_run
    assert records[0]["motion_regions"] == [], "no background model on the first frame"
    assert sum(1 for r in records if r["motion_regions"]) >= len(records) * 0.8
    ids = [d["track_id"] for r in records for d in r["detections"] if d["track_id"] is not None]
    assert ids and min(ids) == 1, "tracker reset: IDs start at 1"
    assert summary["longest_track_frames"] >= 20, "an object keeps its ID across frames"
    print(f"\nvideo: {summary['unique_track_ids']} track IDs, longest {summary['longest_track_frames']} frames, "
          f"{summary['processing_fps']} processed fps, per-module ms {summary['mean_module_ms']}")


def test_video_ocr_every_nth_frame(video_run):
    (_, records, _), _, summary = video_run
    ran = [i for i, r in enumerate(records) if r["metrics"]["ocr_ran"]]
    assert ran == list(range(0, len(records), VIDEO_CFG.ocr_every_n))
    assert summary["ocr_frames"] == len(ran)
    for r in records:
        if not r["metrics"]["ocr_ran"]:
            assert r["ocr_text"] == "" and "ocr" not in r["metrics"]["timings_ms"]


def test_video_h264_output(video_run):
    (video_path, records, _), _, summary = video_run
    assert video_path and Path(video_path).is_file()
    cap = cv2.VideoCapture(video_path)
    try:
        fourcc = struct.pack("<I", int(cap.get(cv2.CAP_PROP_FOURCC))).decode().lower()
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
    finally:
        cap.release()
    assert fourcc in ("h264", "avc1"), fourcc
    assert n == len(records)
    assert fps == pytest.approx(summary["video_info"]["fps"] / VIDEO_CFG.frame_stride, rel=0.01)
    w, h = records[0]["metrics"]["frame_size"]
    assert ok and frame.shape[:2] == (h - h % 2, w - w % 2)


def test_video_results_saved(video_run):
    (_, records, samples), _, summary = video_run
    outs = summary["outputs"]
    assert json.loads(Path(outs["records_json"]).read_text(encoding="utf-8")) == records
    frames = read_csv(outs["frames_csv"])
    assert len(frames) == len(records)
    assert [int(f["frame_index"]) for f in frames] == [r["frame_index"] for r in records]
    boxes = read_csv(outs["detections_csv"])
    assert {b["kind"] for b in boxes} >= {"object", "motion"}
    assert sum(1 for b in boxes if b["kind"] == "object") == sum(len(r["detections"]) for r in records)
    assert json.loads(Path(outs["summary_json"]).read_text(encoding="utf-8"))["frames_processed"] == len(records)
    # Samples: returned as arrays and saved, with paths in the matching record's artifacts.
    assert len([k for k in samples if k.endswith("_annotated")]) == VIDEO_CFG.video_sample_count
    sampled = [r for r in records if r["artifacts"]]
    assert len(sampled) == VIDEO_CFG.video_sample_count
    for r in sampled:
        assert {"annotated", "motion_mask", "flow"} <= set(r["artifacts"])
        assert all(Path(p).is_file() for p in r["artifacts"].values())


def test_video_state_reset_between_videos(pipe, video_run):
    # Second video (different source and size): fresh MOG2 and tracker, IDs restart at 1.
    cfg = replace(CFG, video_start_sec=165.0, max_frames=12, enable_ocr=False)
    path, records, _ = pipe.process_video(CFG.assets_dir / "sample_video.mp4", OUT / "video_reset", cfg=cfg)
    assert path and len(records) == 12
    assert records[0]["motion_regions"] == [] and records[0]["metrics"]["foreground_ratio"] == 0
    ids = [d["track_id"] for r in records for d in r["detections"] if d["track_id"] is not None]
    assert ids and min(ids) == 1
    assert all(not r["metrics"]["ocr_ran"] for r in records)


def test_video_module_failure_is_isolated(pipe, monkeypatch):
    calls = {"n": 0}
    real = pipeline_module.MotionAnalyzer.process

    def flaky(self, frame, gray):  # fail on every 3rd frame
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise RuntimeError("flow exploded")
        return real(self, frame, gray)

    monkeypatch.setattr(pipeline_module.MotionAnalyzer, "process", flaky)
    cfg = replace(VIDEO_CFG, max_frames=9, enable_ocr=False)
    path, records, _ = pipe.process_video(CFG.sample_video, OUT / "video_fail", cfg=cfg)
    failed = [r for r in records if r["metrics"]["errors"]]
    assert len(failed) == 3 and path and Path(path).is_file()
    for r in failed:
        assert r["metrics"]["errors"] == {"motion": "[motion] RuntimeError: flow exploded"}
        assert r["detections"], "tracking still ran"
    assert pipe.last_video_summary["error_counts"] == {"motion": 3}


def test_video_missing_file_names_module(pipe, tmp_path):
    with pytest.raises(ModuleError, match=r"^\[io_utils\]"):
        pipe.process_video(tmp_path / "missing.mp4", tmp_path / "out")
