"""Acceptance run for handbook section 9 (T01-T08) through the integrated pipeline AND the app.

    python tests/acceptance.py

1. Pipeline: runs Pipeline.process_image / process_video on the sample media in this process.
2. App: drives app.py with Streamlit AppTest in a fresh subprocess (default settings, the
   sample image, a PNG upload, the text image upload and the sample video), reading what the
   dashboard shows (metrics, tabs, text, video, downloads) and what it saved.
3. Fresh launch: starts `streamlit run app.py` (the README command) and checks it serves.

Every PASS/FAIL comes from these runs. Writes outputs/acceptance/results.json and
docs/test_results.md. Exit code 1 if any test fails.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config import Config  # noqa: E402
from pipeline import Pipeline  # noqa: E402

CFG = Config()
OUT = CFG.outputs_dir / "acceptance"
VIDEO_START, VIDEO_FRAMES = 17.0, 40  # fixed-camera clip with people walking through
KEY_PHRASES = ["steepest descent", "gradient", "orthogonal", "quadratic", "conjugate gradients"]
PORT = 8611

CRITERIA = {  # what PASS means, fixed before reading results
    "T01": "JPG and PNG: no exception; resized within 960x720; grayscale same size; CLAHE output differs from "
           "grayscale; input array unchanged. App: no error and 3 images in the Preprocessing tab for both.",
    "T02": "Edge map has edge pixels; threshold mask is binary 0/255 and neither empty nor full; HOG descriptor "
           "length 3780 with a non-blank visualization. App: 3 Segmentation images; HOG tab shows length 3780 "
           "and 2 images.",
    "T03": "At least 1 face box on sample_image.jpg (a frontal face). App: Faces metric >= 1.",
    "T04": "At least 2 distinct classes, every confidence in (0, 1]. App: detection table with >= 2 classes.",
    "T05": "Motion regions in >= 80% of frames after the first; foreground and flow > 0; flow arrows change the "
           "frame; every sample frame's mask (what the Motion / flow tab shows) has foreground pixels. "
           "App: Motion / flow tab shows 2 images (mask, flow).",
    "T06": "One track ID present in >= 10 consecutive processed frames, in the pipeline and in the app run; "
           "app shows the annotated video.",
    "T07": f">= {len(KEY_PHRASES) - 1} of {len(KEY_PHRASES)} key phrases from the page and >= 200 confident words; "
           "the app OCR tab shows the same phrases.",
    "T08": "README command starts the server (health and page 200, no traceback other than the standard library's "
           "asyncio socket-reset message on Windows);fresh app process exits 0; "
           "image run executes all 6 enabled modules and video run all 7 with no errors; annotated image and "
           "video are displayed; 4 image and 5 video downloads; every listed output file exists.",
}

HANDBOOK = {  # section 9, verbatim
    "T01": ("Load a normal JPG/PNG.", "No crash; resized, grayscale and enhanced outputs produced."),
    "T02": ("Run segmentation and HOG.", "Edge map, threshold mask and HOG descriptor/visualization produced."),
    "T03": ("Run Haar on a frontal-face sample.", "Face rectangle appears when a face is detectable."),
    "T04": ("Run YOLO on a multi-object sample.", "Multiple labelled boxes and confidence scores appear where supported."),
    "T05": ("Run motion analysis on a short clip with movement.",
            "Foreground mask/regions and optical flow visualization appear."),
    "T06": ("Run tracking on a clip with a moving object.", "Track ID is visible across consecutive frames."),
    "T07": ("Run OCR on a clear text image/frame.", "Recognizable text is shown in OCR panel/output."),
    "T08": ("Run the integrated app from a fresh launch.",
            "All selected modules run; annotated output and results are visible and saved."),
}

# --- app driver (runs in a fresh interpreter) ----------------------------------------------

APP_SCRIPT = r"""
import json, sys
from pathlib import Path
import cv2
from streamlit.testing.v1 import AppTest

root = Path(sys.argv[1]); start, frames = float(sys.argv[2]), int(sys.argv[3])
at = AppTest.from_file(str(root / "app.py"), default_timeout=600).run()

def tabs():
    out = {}
    for t in at.tabs:
        out[t.label] = {"images": len(t.get("image")), "text": [x.value for x in t.text],
                        "info": [x.value for x in t.info], "metrics": {m.label: m.value for m in t.metric},
                        "dataframes": len(t.dataframe)}
    return out

def snap():
    s = {"exceptions": [e.value for e in at.exception], "errors": [e.value for e in at.error],
         "warnings": [w.value for w in at.warning], "metrics": {m.label: m.value for m in at.metric},
         "downloads": [d.label for d in at.get("download_button")], "videos": len(at.get("video")),
         "images": len(at.get("image")), "tabs": tabs(), "dataframes": len(at.dataframe)}
    res = at.session_state["result"] if "result" in at.session_state else None
    if res is not None:
        s["out_dir"] = res["out_dir"]
        if res["kind"] == "image":
            r = res["record"]
            s["record"] = {k: r[k] for k in ("detections", "faces", "ocr_text", "artifacts")}
            s["record"]["metrics"] = {k: v for k, v in r["metrics"].items() if k != "ocr_words"}
            s["image_keys"] = sorted(res["images"])
        else:
            s["video_path"] = res["video_path"]
            s["summary"] = res["summary"]
            s["sample_keys"] = sorted(res["samples"])
    return s

def start_run():
    at.button(key="start").click().run()
    return snap()

out = {"initial": snap()}
out["image_default"] = start_run()
png = cv2.imencode(".png", cv2.imread(str(root / "assets" / "sample_image.jpg")))[1].tobytes()
at.file_uploader(key="image_upload").set_value(("sample_image.png", png, "image/png")).run()
out["image_png_upload"] = start_run()
at.file_uploader(key="image_upload").set_value(
    ("sample_text.jpg", (root / "assets" / "sample_text.jpg").read_bytes(), "image/jpeg")).run()
out["text_upload"] = start_run()
at.radio(key="mode").set_value("Video").run()
at.number_input(key="start_sec").set_value(start)
at.number_input(key="max_frames").set_value(frames)
out["video_default"] = start_run()
print("RESULT " + json.dumps(out), flush=True)
"""


def run_app() -> dict:
    t = time.perf_counter()
    proc = subprocess.run([sys.executable, "-c", APP_SCRIPT, str(ROOT), str(VIDEO_START), str(VIDEO_FRAMES)],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
    out = json.loads(line[len("RESULT "):]) if line else {}
    out["_process"] = {"returncode": proc.returncode, "seconds": round(time.perf_counter() - t, 1),
                       "stderr_tail": proc.stderr[-1500:] if proc.returncode else ""}
    return out


def fresh_launch() -> dict:
    """`streamlit run app.py` from cold: wait for /_stcore/health, fetch /, stop it."""
    log = OUT / "streamlit_launch.log"
    t = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                                 "--server.port", str(PORT)], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        health = page = None
        try:
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2) as r:
                        health = r.status
                    break
                except OSError:
                    time.sleep(1)
            if health == 200:
                with urllib.request.urlopen(f"http://localhost:{PORT}/", timeout=5) as r:
                    page = r.status
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
    text = log.read_text(encoding="utf-8", errors="replace")
    # Python 3.10's Windows asyncio (Proactor) logs a ConnectionResetError traceback when an HTTP
    # client such as this check closes its socket; it comes from the standard library, not the app.
    blocks = text.split("Traceback (most recent call last):")[1:]
    benign = [b for b in blocks if "_call_connection_lost" in b and "ConnectionResetError" in b]
    return {"health": health, "page": page, "seconds_to_ready": round(time.perf_counter() - t, 1),
            "traceback_in_log": len(blocks) > len(benign), "ignored_socket_resets": len(benign),
            "log": str(log)}


# --- pipeline runs ----------------------------------------------------------------------

def save(name: str, img: np.ndarray) -> str:
    path = OUT / name
    cv2.imwrite(str(path), img)
    return str(path.relative_to(ROOT))


def longest_consecutive_track(records: list[dict]) -> tuple[int | None, int]:
    """Longest run of processed frames in a row that contain the same track ID."""
    best_id, best, current = None, 0, {}
    for r in records:
        ids = {d["track_id"] for d in r["detections"] if d["track_id"] is not None}
        current = {i: current.get(i, 0) + 1 for i in ids}
        for i, n in current.items():
            if n > best:
                best_id, best = i, n
    return best_id, best


def run_pipeline() -> dict:
    pipe = Pipeline(CFG)
    pipe.warmup()
    res: dict = {}
    jpg = cv2.imread(str(CFG.sample_image))
    png_path = OUT / "sample_image.png"
    cv2.imwrite(str(png_path), jpg)
    for name, img in (("jpg", jpg), ("png", cv2.imread(str(png_path)))):
        before = img.copy()
        annotated, rec, images = pipe.process_image(img, out_dir=OUT / f"image_{name}")
        res[f"image_{name}"] = {"rec": rec, "images": images, "annotated": annotated,
                                "input_unchanged": bool(np.array_equal(img, before)), "input_shape": img.shape}
    annotated, rec, images = pipe.process_image(cv2.imread(str(CFG.sample_text_image)), out_dir=OUT / "text")
    res["text"] = {"rec": rec, "images": images}
    cfg = Config(video_start_sec=VIDEO_START, max_frames=VIDEO_FRAMES)
    path, records, samples = pipe.process_video(CFG.sample_video, OUT / "video", cfg=cfg)
    res["video"] = {"path": path, "records": records, "samples": samples, "summary": pipe.last_video_summary}
    return res


# --- checks -----------------------------------------------------------------------------

def check(results: dict, pipe: dict, app: dict, launch: dict) -> None:
    def add(tid, pipeline_actual, app_actual, ok, notes=""):
        results[tid] = {"input": HANDBOOK[tid][0], "expected": HANDBOOK[tid][1], "pipeline": pipeline_actual,
                        "app": app_actual, "pass": bool(ok), "notes": notes}

    a_img, a_png, a_txt, a_vid = (app.get(k, {}) for k in ("image_default", "image_png_upload", "text_upload",
                                                            "video_default"))

    # T01
    parts, ok = [], True
    for name in ("jpg", "png"):
        r = pipe[f"image_{name}"]
        im = r["images"]
        h, w = r["input_shape"][:2]
        rh, rw = im["resized"].shape[:2]
        changed = float(np.mean(cv2.absdiff(im["enhanced"], im["gray"])))
        good = (rw <= CFG.max_width and rh <= CFG.max_height and im["gray"].ndim == 2
                and im["gray"].shape == (rh, rw) and changed > 0 and r["input_unchanged"]
                and "preprocessing" not in r["rec"]["metrics"]["errors"])
        ok &= good
        save(f"T01_{name}_resized.jpg", im["resized"]); save(f"T01_{name}_gray.png", im["gray"])
        save(f"T01_{name}_enhanced.png", im["enhanced"])
        parts.append(f"{name.upper()} {w}x{h} -> resized {rw}x{rh}, grayscale {rw}x{rh}, CLAHE enhanced "
                     f"(mean change {changed:.1f} grey levels); input unchanged: {r['input_unchanged']}")
    app_ok = True
    app_parts = []
    for label, s in (("JPG sample", a_img), ("PNG upload", a_png)):
        n = s.get("tabs", {}).get("Preprocessing", {}).get("images", 0)
        good = not s.get("exceptions") and not s.get("errors") and n == 3
        app_ok &= good
        app_parts.append(f"{label}: no exception/error = {not s.get('exceptions') and not s.get('errors')}, "
                         f"Preprocessing tab shows {n} images (resized, grayscale, enhanced)")
    add("T01", "; ".join(parts) + ". Saved outputs/acceptance/T01_*.", "; ".join(app_parts), ok and app_ok)

    # T02
    r = pipe["image_jpg"]
    im, m = r["images"], r["rec"]["metrics"]
    edges_px = int(np.count_nonzero(im["edges"]))
    mask_vals = sorted(int(v) for v in np.unique(im["mask"]))
    mask_white = float(np.count_nonzero(im["mask"]) / im["mask"].size)
    hog_len = m.get("hog_descriptor_length")
    ok = (edges_px > 0 and mask_vals == [0, 255] and 0 < mask_white < 1 and hog_len == 3780
          and im["hog_visualization"].max() > 0)
    save("T02_edges.png", im["edges"]); save("T02_threshold_mask.png", im["mask"])
    save("T02_contours.jpg", im["contours"]); save("T02_hog_visualization.png", im["hog_visualization"])
    tabs = a_img.get("tabs", {})
    seg_imgs, hog_tab = tabs.get("Segmentation", {}).get("images", 0), tabs.get("HOG", {})
    app_ok = seg_imgs == 3 and hog_tab.get("metrics", {}).get("Descriptor length") == "3780" and hog_tab.get("images") == 2
    add("T02",
        f"Canny edge map: {edges_px} edge pixels; {CFG.threshold_method} threshold mask values {mask_vals} "
        f"({100 * mask_white:.0f}% white); {m.get('contour_count')} contours; HOG descriptor length {hog_len} "
        f"on the {m.get('hog_source')} ({m.get('hog_source_reason')}), visualization produced. Saved T02_*.",
        f"Segmentation tab shows {seg_imgs} images (edges, mask, contours); HOG tab shows descriptor length "
        f"{hog_tab.get('metrics', {}).get('Descriptor length')}, source {hog_tab.get('metrics', {}).get('HOG source')}, "
        f"{hog_tab.get('images')} images (window, visualization)",
        ok and app_ok)

    # T03
    faces = r["rec"]["faces"]
    save("T03_T04_annotated.jpg", r["annotated"])
    app_faces = a_img.get("metrics", {}).get("Faces")
    add("T03", f"sample_image.jpg (frontal face): {len(faces)} face box(es) {[(f['x1'], f['y1'], f['x2'], f['y2']) for f in faces]}"
               ", drawn green and labelled 'Face' in T03_T04_annotated.jpg",
        f"Faces metric = {app_faces}; annotated image shown", len(faces) >= 1 and app_faces not in (None, "0"),
        "Haar marks face-like regions only; no identity recognition.")

    # T04
    dets = r["rec"]["detections"]
    classes = sorted({d["class_name"] for d in dets})
    app_dets = a_img.get("record", {}).get("detections", [])
    add("T04", f"{len(dets)} boxes, {len(classes)} classes: "
               + ", ".join(f"{d['class_name']} {d['confidence']:.2f}" for d in dets) + " (labels drawn as 'class conf')",
        f"Objects metric = {a_img.get('metrics', {}).get('Objects')}; detection table rows = {len(app_dets)} "
        f"({', '.join(sorted({d['class_name'] for d in app_dets}))})",
        len(classes) >= 2 and all(0 < d["confidence"] <= 1 for d in dets)
        and len({d['class_name'] for d in app_dets}) >= 2)

    # T05
    v = pipe["video"]
    recs, s = v["records"], v["summary"]
    later = recs[1:]
    with_regions = sum(1 for x in later if x["motion_regions"])
    fg = [x["metrics"].get("foreground_ratio", 0) for x in later]
    flow = [x["metrics"].get("mean_flow", 0) for x in later]
    mask_key = next((k for k in v["samples"] if k.endswith("_motion_mask")), None)
    flow_key = next((k for k in v["samples"] if k.endswith("_flow")), None)
    flow_differs = False
    if flow_key:
        frame_key = flow_key.replace("_flow", "_resized")
        flow_differs = bool(np.count_nonzero(cv2.absdiff(v["samples"][flow_key], v["samples"][frame_key])) > 0)
        save("T05_motion_mask.png", v["samples"][mask_key]); save("T05_optical_flow.jpg", v["samples"][flow_key])
    av = a_vid.get("tabs", {}).get("Motion / flow", {})
    sample_masks = {k: v["samples"][k] for k in v["samples"] if k.endswith("_motion_mask")}
    masks_with_fg = sum(1 for m_ in sample_masks.values() if np.count_nonzero(m_) > 0)
    ok = (with_regions >= 0.8 * len(later) and max(fg) > 0 and max(flow) > 0 and flow_differs
          and sample_masks and masks_with_fg == len(sample_masks))
    add("T05",
        f"sample_video_2.mp4 from {VIDEO_START:.0f} s, {len(recs)} processed frames (stride {CFG.frame_stride}): "
        f"motion regions in {with_regions}/{len(later)} frames after the first; foreground median "
        f"{100 * float(np.median(fg)):.1f}%; mean optical flow median {float(np.median(flow)):.2f} px/frame; "
        f"flow arrows drawn: {flow_differs}; sample frames shown in the app with a non-empty mask: "
        f"{masks_with_fg}/{len(sample_masks)}. Saved T05_motion_mask.png, T05_optical_flow.jpg.",
        f"Motion / flow tab shows {av.get('images')} images (MOG2 mask, flow arrows); video summary "
        f"'Frames with motion' = {a_vid.get('metrics', {}).get('Frames with motion')}",
        ok and av.get("images") == 2)

    # T06
    tid, run = longest_consecutive_track(recs)
    app_s = a_vid.get("summary", {})
    app_recs = []
    if app_s.get("outputs", {}).get("records_json"):
        app_recs = json.loads(Path(app_s["outputs"]["records_json"]).read_text(encoding="utf-8"))
    app_tid, app_run = longest_consecutive_track(app_recs) if app_recs else (None, 0)
    ann_key = next((k for k in v["samples"] if k.endswith("_annotated")), None)
    if ann_key:
        save("T06_tracks_frame.jpg", v["samples"][ann_key])
    add("T06",
        f"{s['unique_track_ids']} track IDs; ID #{tid} present in {run} consecutive processed frames "
        f"(of {len(recs)}); IDs drawn as '#id class conf' with trails in {Path(v['path']).name if v['path'] else 'no video'}"
        " and T06_tracks_frame.jpg",
        f"Video player shown ({a_vid.get('videos')}); Track IDs metric = {a_vid.get('metrics', {}).get('Track IDs')}; "
        f"longest consecutive ID in the app run: #{app_tid} for {app_run} frames",
        run >= 10 and app_run >= 10 and a_vid.get("videos") == 1)

    # T07
    t = pipe["text"]["rec"]
    flat = " ".join(t["ocr_text"].lower().split())
    found = [p for p in KEY_PHRASES if p in flat]
    shown = " ".join(" ".join(a_txt.get("tabs", {}).get("OCR", {}).get("text", [])).lower().split())
    app_found = [p for p in KEY_PHRASES if p in shown]
    first = next((ln for ln in t["ocr_text"].splitlines() if "steepest" in ln.lower()), "")
    add("T07",
        f"sample_text.jpg: {len(t['ocr_text'].splitlines())} lines, {t['metrics'].get('ocr_word_count')} words "
        f"(mean confidence {t['metrics'].get('ocr_mean_confidence')}); key phrases found {len(found)}/{len(KEY_PHRASES)}; "
        f"e.g. \"{first.strip()}\". Saved text/ocr_text.txt.",
        f"OCR tab text contains {len(app_found)}/{len(KEY_PHRASES)} key phrases",
        len(found) >= len(KEY_PHRASES) - 1 and len(app_found) >= len(KEY_PHRASES) - 1
        and (t["metrics"].get("ocr_word_count") or 0) >= 200,
        "Not found: " + (", ".join(f'"{p}"' for p in KEY_PHRASES if p not in found) or "none")
        + ". Curved lines at the page bottom and the figure axes read poorly (documented limitation).")

    # T08
    enabled_img = {"preprocessing", "segmentation", "face_detection", "object_detection", "features", "ocr"}
    img_m = a_img.get("record", {}).get("metrics", {})
    img_ran = set(img_m.get("timings_ms", {}))
    arts = a_img.get("record", {}).get("artifacts", {})
    img_saved = bool(arts) and all(Path(p).is_file() for p in arts.values())
    vid_mods = set(app_s.get("mean_module_ms", {}))
    enabled_vid = {"preprocessing", "segmentation", "face_detection", "tracking", "features", "motion", "ocr"}
    vid_saved = bool(app_s.get("outputs")) and all(Path(p).is_file() for p in app_s["outputs"].values()) \
        and bool(a_vid.get("video_path")) and Path(a_vid["video_path"]).is_file()
    proc = app.get("_process", {})
    readme_cmd = "streamlit run app.py" in (ROOT / "README.md").read_text(encoding="utf-8")
    ok = (launch["health"] == 200 and launch["page"] == 200 and not launch["traceback_in_log"] and readme_cmd
          and proc.get("returncode") == 0 and img_ran == enabled_img and not img_m.get("errors")
          and app_s.get("error_counts") == {} and enabled_vid <= vid_mods
          and img_saved and vid_saved and a_img.get("images", 0) >= 1 and a_vid.get("videos") == 1
          and len(a_img.get("downloads", [])) == 4 and len(a_vid.get("downloads", [])) == 5
          and all(not app.get(k, {}).get("exceptions") for k in app if not k.startswith("_")))
    add("T08",
        f"README command `streamlit run app.py`: ready in {launch['seconds_to_ready']} s, health {launch['health']}, "
        f"page {launch['page']}, traceback in log: {launch['traceback_in_log']}"
        + (f" (ignored {launch['ignored_socket_resets']} asyncio socket-reset traceback(s) from Python's Windows "
           "event loop when the check's HTTP client disconnects)" if launch.get("ignored_socket_resets") else "")
        + ".",
        f"Fresh app process (exit code {proc.get('returncode')}, {proc.get('seconds')} s), default settings. "
        f"Image: modules run {sorted(img_ran)}, errors {img_m.get('errors')}, annotated image shown, "
        f"{len(a_img.get('downloads', []))} downloads, {len(arts)} files saved in "
        f"{Path(a_img['out_dir']).relative_to(ROOT).as_posix() if a_img.get('out_dir') else '?'}. "
        f"Video: modules run {sorted(vid_mods)}, errors {app_s.get('error_counts')}, video player shown, "
        f"{len(a_vid.get('downloads', []))} downloads, outputs saved: {vid_saved}.",
        ok)


# --- definition of done: evidence items (section 1.2 "Evidence", section 12) ----------------

def evidence_checks() -> list[tuple[str, bool, str]]:
    from importlib.metadata import PackageNotFoundError, version

    out = []
    mismatched = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        name, want = (s.strip() for s in line.split("=="))
        try:
            have = version(name)
        except PackageNotFoundError:
            have = "missing"
        if have != want:
            mismatched.append(f"{name} {want} (installed {have})")
    out.append(("requirements.txt matches the tested environment", not mismatched,
                "all pinned versions installed" if not mismatched else "; ".join(mismatched)))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    parts = {"setup": "pip install -r requirements.txt" in readme, "Tesseract install": "tesseract" in readme.lower(),
             "launch": "streamlit run app.py" in readme}
    out.append(("README has setup, Tesseract installation and launch steps", all(parts.values()),
                ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in parts.items())))

    media = [CFG.sample_image, CFG.sample_text_image, CFG.sample_video]
    out.append(("Sample image and video available", all(p.is_file() for p in media),
                ", ".join(f"{p.name}: {'yes' if p.is_file() else 'missing'}" for p in media)))

    shots = [p for p in (ROOT / "screenshots").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    out.append(("At least 3 screenshots in screenshots/", len(shots) >= 3, f"{len(shots)} found"))

    rec_ext = (".mp4", ".webm", ".mov", ".gif", ".mkv")
    recs = [p for d in ("screenshots", "docs") for p in (ROOT / d).glob("*") if p.suffix.lower() in rec_ext]
    out.append(("Short demo recording included", bool(recs), ", ".join(p.name for p in recs) or "none found"))

    reports = [p for p in (ROOT / "docs").glob("*report*") if p.suffix.lower() in (".docx", ".pdf", ".md")]
    out.append(("Project report (docs/project_report.docx)", bool(reports),
                ", ".join(p.name for p in reports) or "none found"))

    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    risky = [f for f in tracked if Path(f).name in (".env", "secrets.toml", "credentials.json")
             or f.startswith((".venv/", "venv/", "virt/")) or f.endswith(".pt")]
    out.append(("No secrets, environments or weights committed", not risky, ", ".join(risky) or "none tracked"))
    return out


# --- report -----------------------------------------------------------------------------

def versions() -> dict:
    import streamlit
    import torch
    import ultralytics
    from modules.ocr import OCRReader
    return {"python": platform.python_version(), "os": f"{platform.system()} {platform.version()}",  # release() says "10" on Windows 11
            "cpu": platform.processor(), "opencv": cv2.__version__, "ultralytics": ultralytics.__version__,
            "torch": torch.__version__, "cuda": torch.cuda.is_available(), "streamlit": streamlit.__version__,
            "tesseract": OCRReader(CFG).version, "yolo_weights": CFG.yolo_weights.name}


def git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return head + (" + uncommitted changes" if dirty else "")
    except OSError:
        return "unknown"


def write_markdown(results: dict, env: dict, started: str, seconds: float,
                   evidence: list[tuple[str, bool, str]]) -> Path:
    def esc(s: str) -> str:
        return str(s).replace("|", "\\|").replace("\n", " ")

    passed = sum(r["pass"] for r in results.values())
    lines = [
        "# Test results: handbook section 9 (T01–T08)",
        "",
        f"Generated by `python tests/acceptance.py` on {started} ({seconds:.0f} s). Every result below comes "
        "from that run; nothing is filled in by hand. Rerun the command to reproduce.",
        "",
        f"**Result: {passed}/{len(results)} passed.**",
        "",
        "## How each test was run",
        "",
        "- **Pipeline:** `Pipeline.process_image` / `process_video` called directly on the sample media.",
        "- **App:** the real `app.py` driven headlessly with Streamlit AppTest in a fresh Python process: "
        "default settings with the sample image, a PNG upload of the same image, an upload of "
        f"`sample_text.jpg`, then Video mode with `sample_video_2.mp4` from {VIDEO_START:.0f} s, "
        f"{VIDEO_FRAMES} processed frames. The checks read what the dashboard displays (metrics, tabs, text, "
        "video player, download buttons) and the files it saved.",
        "- **Fresh launch (T08):** the README command `streamlit run app.py` started from cold, checked via "
        "`/_stcore/health` and the page URL, then stopped.",
        "- Evidence images: `outputs/acceptance/` (git-ignored).",
        "",
        "## Environment",
        "",
        "| Item | Value |",
        "|---|---|",
        *[f"| {k} | {esc(v)} |" for k, v in env.items()],
        f"| code | {git_commit()} |",
        "",
        "## Results",
        "",
        "| ID | Input / action | Expected (handbook) | Actual: pipeline | Actual: app | Result |",
        "|---|---|---|---|---|---|",
    ]
    for tid, r in results.items():
        res = "**PASS**" if r["pass"] else "**FAIL**"
        actual_app = r["app"] + (f" *Note: {r['notes']}*" if r["notes"] else "")
        lines.append(f"| {tid} | {esc(r['input'])} | {esc(r['expected'])} | {esc(r['pipeline'])} | "
                     f"{esc(actual_app)} | {res} |")
    lines += ["", "## Pass criteria", "", "| ID | Criterion |", "|---|---|"]
    lines += [f"| {t} | {esc(CRITERIA[t])} |" for t in results]
    lines += ["", "## Definition of done: evidence items", "",
              "Handbook section 1.2 (Evidence) and section 12 items that T01–T08 do not cover, checked by the "
              "same run.", "", "| Item | Status | Detail |", "|---|---|---|"]
    lines += [f"| {esc(item)} | {'**PASS**' if ok else '**FAIL**'} | {esc(detail)} |" for item, ok, detail in evidence]
    failing = [t for t, r in results.items() if not r["pass"]]
    lines += ["", "## Still failing", ""]
    lines += [f"- {t}: see the row above." for t in failing] or ["- T01–T08: none."]
    lines += [f"- {item}: {detail}." for item, ok, detail in evidence if not ok]
    path = ROOT / "docs" / "test_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now().strftime("%Y-%m-%d %H:%M")
    t0 = time.perf_counter()
    print("fresh launch ...", flush=True)
    launch = fresh_launch()
    print("app (AppTest subprocess) ...", flush=True)
    app = run_app()
    print("pipeline ...", flush=True)
    pipe = run_pipeline()
    results: dict = {}
    check(results, pipe, app, launch)
    seconds = time.perf_counter() - t0
    env = versions()
    (OUT / "results.json").write_text(json.dumps({"started": started, "environment": env, "launch": launch,
                                                  "app_process": app.get("_process"), "results": results},
                                                 indent=1), encoding="utf-8")
    evidence = evidence_checks()
    md = write_markdown(results, env, started, seconds, evidence)
    for tid, r in results.items():
        print(f"{tid} {'PASS' if r['pass'] else 'FAIL'}\n  pipeline: {r['pipeline']}\n  app: {r['app']}")
    for item, ok, detail in evidence:
        print(f"DoD {'PASS' if ok else 'FAIL'}: {item} ({detail})")
    if app.get("_process", {}).get("returncode"):
        print("app stderr:", app["_process"]["stderr_tail"])
    print(f"\nwrote {md.relative_to(ROOT)}; {sum(r['pass'] for r in results.values())}/{len(results)} passed")
    return 0 if all(r["pass"] for r in results.values()) else 1


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())
