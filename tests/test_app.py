"""App tests: run app.py headlessly (Streamlit AppTest) in a subprocess through every input path,
then require the process to EXIT. A hang at exit (e.g. the OpenCL/torch deadlock) fails the test
instead of freezing the demo.

Scenarios: sample image with YOLO on/off, uploaded text image (OCR), corrupt image upload,
sample video, uploaded video, corrupt video upload. Also unit tests for the app's helpers.

Run:  python -m pytest tests/test_app.py -v -s
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402

SCRIPT = r"""
import json, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

root = Path(sys.argv[1])
at = AppTest.from_file(str(root / "app.py"), default_timeout=300).run()

def snap():
    return {
        "exc": [e.value for e in at.exception],
        "err": [e.value for e in at.error],
        "warn": [w.value for w in at.warning],
        "info": [i.value for i in at.info],
        "metrics": {m.label: m.value for m in at.metric},
        "text": [t.value for t in at.text],
        "downloads": [d.label for d in at.get("download_button")],
        "videos": len(at.get("video")),
        "images": len(at.get("imgs")),
    }

def start():
    at.button(key="start").click().run()
    return snap()

out = {"initial": snap()}

# --- images ---
at.checkbox(key="ocr").set_value(False)
for yolo in (True, False):
    at.checkbox(key="yolo").set_value(yolo)
    out[f"image_yolo_{yolo}"] = start()
at.checkbox(key="yolo").set_value(True)
at.checkbox(key="ocr").set_value(True)
at.file_uploader(key="image_upload").set_value(
    ("page.jpg", (root / "assets" / "sample_text.jpg").read_bytes(), "image/jpeg")).run()
out["image_upload_text"] = start()
at.file_uploader(key="image_upload").set_value(("broken.jpg", b"this is not an image", "image/jpeg")).run()
out["image_upload_bad"] = start()

# --- videos ---
at.radio(key="mode").set_value("Video").run()
at.number_input(key="max_frames").set_value(8)
at.number_input(key="start_sec").set_value(17.0)
at.number_input(key="ocr_every").set_value(4)
out["video_sample"] = start()
at.file_uploader(key="video_upload").set_value(
    ("clip.mp4", (root / "assets" / "sample_video_2.mp4").read_bytes(), "video/mp4")).run()
at.number_input(key="start_sec").set_value(5.0)
at.checkbox(key="ocr").set_value(False)
out["video_upload"] = start()
at.file_uploader(key="video_upload").set_value(("broken.mp4", b"\x00" * 4096, "video/mp4")).run()
out["video_upload_bad"] = start()
at.file_uploader(key="video_upload").set_value(
    ("clip.mp4", (root / "assets" / "sample_video_2.mp4").read_bytes(), "video/mp4")).run()
at.number_input(key="start_sec").set_value(3600.0)
out["video_past_end"] = start()
print("RESULT " + json.dumps(out), flush=True)
"""


def test_app_runs_all_inputs_and_exits():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(ROOT)],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )  # TimeoutExpired here means the app hung (often at interpreter exit)
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
    out = json.loads(line[len("RESULT "):])
    for name, run in out.items():
        assert run["exc"] == [], (name, run["exc"])
        print(f"\n{name}: metrics={run['metrics']} downloads={run['downloads']} errors={run['err']}")

    assert any("press **Start**" in i for i in out["initial"]["info"])

    on, off = out["image_yolo_True"], out["image_yolo_False"]
    for run in (on, off):
        assert run["err"] == []
        assert run["downloads"] == ["Annotated image", "Records JSON", "Frames CSV", "Detections CSV"]
    assert int(on["metrics"]["Objects"]) >= 2 and int(on["metrics"]["Faces"]) >= 1
    assert on["metrics"]["HOG source"] == "Person ROI"
    assert off["metrics"]["Objects"] == "0" and off["metrics"]["HOG source"] == "Full frame"
    assert any("YOLO object detection is turned off" in i for i in off["info"])

    text = out["image_upload_text"]
    assert text["err"] == []
    assert any("steepest descent" in t for t in text["text"]), "OCR text panel"

    bad = out["image_upload_bad"]
    assert any("Could not read **broken.jpg** as an image" in e for e in bad["err"])
    assert bad["downloads"] == [] and "Objects" not in bad["metrics"], "no stale result after a bad file"

    for name in ("video_sample", "video_upload"):
        v = out[name]
        assert v["err"] == [] and v["videos"] == 1, name
        assert v["metrics"]["Frames processed"] == "8"
        assert int(v["metrics"]["Track IDs"]) >= 1
        assert v["downloads"] == ["Annotated video", "Records JSON", "Frames CSV", "Detections CSV", "Summary JSON"]
    assert "HOG source" in out["video_sample"]["metrics"], "HOG tab filled from a sample frame"

    assert any("Could not process **broken.mp4**" in e for e in out["video_upload_bad"]["err"])
    assert any("past the end of the video" in w for w in out["video_past_end"]["warn"])


# --- helpers ------------------------------------------------------------------------

def test_decode_image_rejects_non_images():
    assert app.decode_image(b"") is None
    assert app.decode_image(b"not an image") is None
    img = app.decode_image((ROOT / "assets" / "sample_image.jpg").read_bytes())
    assert img is not None and img.ndim == 3


def test_check_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00" * 1024)
    assert app.check_video(bad) is not None
    assert app.check_video(tmp_path / "missing.mp4") is not None
    assert app.check_video(ROOT / "assets" / "sample_video_2.mp4") is None


def test_rgb_conversion_only_at_display():
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[..., 0] = 255  # blue in BGR
    assert app.rgb(bgr)[0, 0].tolist() == [0, 0, 255]
    gray = np.zeros((2, 2), np.uint8)
    assert app.rgb(gray) is gray


def test_friendly_error_keeps_module_name():
    msg = app.friendly_error("[ocr] RuntimeError: ocr: Tesseract failed")
    assert "OCR" in msg and "`ocr`" in msg and "Tesseract failed" in msg
    assert app.friendly_error("plain message") == "plain message"


def test_track_and_class_summaries():
    def det(tid, cls, conf):
        return {"class_name": cls, "confidence": conf, "x1": 0, "y1": 0, "x2": 1, "y2": 1, "track_id": tid}
    records = [
        {"timestamp_sec": 1.0, "detections": [det(1, "person", 0.9), det(2, "car", 0.5)]},
        {"timestamp_sec": 2.0, "detections": [det(1, "person", 0.7), det(None, "person", 0.4)]},
    ]
    tracks = app.track_rows(records)
    assert tracks[0] == {"track_id": 1, "label": "person", "frames": 2, "first_sec": 1.0, "last_sec": 2.0,
                         "mean_confidence": 0.8}
    classes = {r["label"]: r for r in app.class_rows(records)}
    assert classes["person"] == {"label": "person", "detections": 3, "frames": 2, "track_ids": 1}
    assert classes["car"]["track_ids"] == 1
