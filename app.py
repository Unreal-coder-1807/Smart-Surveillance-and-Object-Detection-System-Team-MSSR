"""Streamlit dashboard: the single entry point.

Launch with:  streamlit run app.py

Thin UI over pipeline.Pipeline: the pipeline (YOLO, tracker, Haar, Tesseract) is cached once per
server; motion and tracking state are reset by Pipeline.process_video for every video.
Frames stay BGR until display (rgb()).
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import streamlit as st

from config import Config
from pipeline import HOG_SOURCE_PERSON, ModuleError, Pipeline

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v", "webm"]
HOG_SOURCE_LABELS = {HOG_SOURCE_PERSON: "Person ROI", "full_frame": "Full frame"}
MODULE_NAMES = {
    "preprocessing": "Preprocessing", "segmentation": "Segmentation", "face_detection": "Haar face detection",
    "object_detection": "YOLO detection", "tracking": "Tracking", "features": "HOG", "motion": "Motion",
    "ocr": "OCR", "io_utils": "File input/output", "video_writer": "Video writer",
}
PREVIEW_INTERVAL_SEC = 0.5  # live preview refresh during video processing (keeps the UI responsive)


# --- cached resources -------------------------------------------------------------------

@st.cache_resource
def get_pipeline() -> Pipeline:
    # One pipeline per server: models load once; warm YOLO up so the first frame isn't slow.
    pipe = Pipeline(Config())
    try:
        pipe.warmup()
    except ModuleError:
        pass  # reported per run in metrics["errors"]
    return pipe


@st.cache_resource
def get_run_lock() -> threading.Lock:
    # The cached tracker holds per-video state, so only one run at a time across browser tabs.
    return threading.Lock()


# --- helpers (no Streamlit calls; unit-tested) -------------------------------------------

def rgb(img: np.ndarray) -> np.ndarray:
    """BGR (internal) -> RGB (display). Grayscale passes through."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_image(data: bytes) -> Optional[np.ndarray]:
    """Decode uploaded bytes to a BGR image, or None if they are not a readable image."""
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def check_video(path: Path) -> Optional[str]:
    """Return None if OpenCV can read at least one frame, else a user-facing reason."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return "it could not be opened as a video"
        ok, frame = cap.read()
        if not ok or frame is None:
            return "no frames could be decoded from it"
        return None
    finally:
        cap.release()


def run_dir(cfg: Config, name: str) -> Path:
    """New output folder per run: outputs/app/<time>_<input name>."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:40] or "input"
    return cfg.outputs_dir / "app" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{stem}"


def detection_rows(detections: list[dict]) -> list[dict]:
    rows = []
    for d in detections:
        row = {"label": d["class_name"], "confidence": round(d["confidence"], 3)}
        if d.get("track_id") is not None:
            row = {"track_id": d["track_id"], **row}
        rows.append({**row, "x1": d["x1"], "y1": d["y1"], "x2": d["x2"], "y2": d["y2"]})
    return rows


def track_rows(records: list[dict]) -> list[dict]:
    """One row per track ID: most common label, frames seen, first/last time, mean confidence."""
    tracks: dict[int, dict[str, Any]] = defaultdict(lambda: {"labels": Counter(), "conf": [], "t": []})
    for r in records:
        for d in r["detections"]:
            if d.get("track_id") is None:
                continue
            t = tracks[d["track_id"]]
            t["labels"][d["class_name"]] += 1
            t["conf"].append(d["confidence"])
            t["t"].append(r["timestamp_sec"])
    rows = [{"track_id": tid, "label": t["labels"].most_common(1)[0][0], "frames": len(t["conf"]),
             "first_sec": min(t["t"]), "last_sec": max(t["t"]),
             "mean_confidence": round(float(np.mean(t["conf"])), 3)} for tid, t in tracks.items()]
    return sorted(rows, key=lambda r: (-r["frames"], r["track_id"]))


def class_rows(records: list[dict]) -> list[dict]:
    """Per class: total detections, frames containing it, distinct track IDs."""
    det, frames, ids = Counter(), Counter(), defaultdict(set)
    for r in records:
        seen = set()
        for d in r["detections"]:
            det[d["class_name"]] += 1
            seen.add(d["class_name"])
            if d.get("track_id") is not None:
                ids[d["class_name"]].add(d["track_id"])
        frames.update(seen)
    return [{"label": c, "detections": n, "frames": frames[c], "track_ids": len(ids[c])}
            for c, n in det.most_common()]


def friendly_error(msg: str) -> str:
    """'[ocr] RuntimeError: ...' -> 'OCR failed: RuntimeError: ...' (module name kept)."""
    m = re.match(r"\[(\w+)\]\s*(.*)", msg, re.S)
    if not m:
        return msg
    return f"**{MODULE_NAMES.get(m.group(1), m.group(1))}** failed (`{m.group(1)}`): {m.group(2)}"


# --- sidebar ------------------------------------------------------------------------------

def sidebar(pipe: Pipeline) -> dict[str, Any]:
    base = pipe.cfg
    s: dict[str, Any] = {}
    with st.sidebar:
        st.header("Input")
        s["mode"] = st.radio("Input type", ["Image", "Video"], horizontal=True, key="mode")
        if s["mode"] == "Image":
            s["upload"] = st.file_uploader("Upload an image", type=IMAGE_TYPES, key="image_upload")
            st.caption(f"No upload: uses assets/{base.sample_image.name}")
        else:
            s["upload"] = st.file_uploader("Upload a video", type=VIDEO_TYPES, key="video_upload")
            st.caption(f"No upload: uses assets/{base.sample_video.name}")

        st.header("Detection")
        s["conf"] = st.slider("YOLO confidence", 0.05, 0.95, float(base.yolo_conf), 0.05, key="conf")
        names = sorted(set(pipe._detector.names.values())) if pipe._detector is not None else []
        s["classes"] = st.multiselect("Classes (empty = all)", names, key="classes",
                                      help="Only these COCO classes are kept.") if names else []

        st.header("Modules")
        s["seg"] = st.checkbox("Segmentation (Canny + threshold)", base.enable_segmentation, key="seg")
        s["yolo"] = st.checkbox("YOLO object detection", base.enable_objects, key="yolo")
        s["faces"] = st.checkbox("Haar face detection", base.enable_faces, key="faces")
        s["hog"] = st.checkbox("HOG features", base.enable_hog, key="hog")
        s["ocr"] = st.checkbox("OCR (Tesseract)", base.enable_ocr, key="ocr")
        if s["mode"] == "Video":
            s["track"] = st.checkbox("Tracking (ByteTrack)", base.enable_tracking, key="track",
                                     disabled=not s["yolo"], help="Needs YOLO object detection.")
            s["motion"] = st.checkbox("Motion (background subtraction)", base.enable_motion, key="motion")
            s["flow"] = st.checkbox("Optical flow", base.enable_optical_flow, key="flow", disabled=not s["motion"])

            st.header("Video sampling")
            s["stride"] = st.slider("Frame stride (process every Nth frame)", 1, 10, int(base.frame_stride),
                                    key="stride")
            s["max_frames"] = int(st.number_input("Max processed frames", 1, 5000, int(base.max_frames or 300),
                                                  step=10, key="max_frames"))
            s["start_sec"] = float(st.number_input("Start at (seconds)", 0.0, 36000.0, float(base.video_start_sec),
                                                   step=1.0, key="start_sec"))
            s["ocr_every"] = int(st.number_input("OCR every Nth processed frame", 1, 500, int(base.ocr_every_n),
                                                 key="ocr_every", disabled=not s["ocr"]))

        st.header("Status")
        st.write("YOLO:", f"loaded ({pipe._detector.device})" if pipe._detector is not None else "not loaded")
        st.write("Tesseract:", "found" if base.tesseract_cmd else "not found (OCR will report an error)")
        s["start"] = st.button("Start", type="primary", key="start", width="stretch")
    return s


def run_config(base: Config, s: dict[str, Any]) -> Config:
    cfg = replace(base, yolo_conf=s["conf"], yolo_classes=s["classes"] or None,
                  enable_segmentation=s["seg"], enable_objects=s["yolo"], enable_faces=s["faces"],
                  enable_hog=s["hog"], enable_ocr=s["ocr"])
    if s["mode"] == "Video":
        cfg = replace(cfg, enable_tracking=s["track"], enable_motion=s["motion"],
                      enable_optical_flow=s["motion"] and s["flow"], frame_stride=s["stride"],
                      max_frames=s["max_frames"], video_start_sec=s["start_sec"], ocr_every_n=s["ocr_every"])
    return cfg


# --- running ------------------------------------------------------------------------------

def run_image(pipe: Pipeline, cfg: Config, upload) -> Optional[dict]:
    if upload is not None:
        name, image = upload.name, decode_image(upload.getvalue())
        if image is None:
            st.error(f"Could not read **{name}** as an image. The file may be corrupt or not an image; "
                     "try a JPG or PNG.")
            return None
    else:
        name, image = cfg.sample_image.name, cv2.imread(str(cfg.sample_image))
        if image is None:
            st.error(f"Sample image missing: {cfg.sample_image}")
            return None
    out_dir = run_dir(cfg, name)
    try:
        with st.spinner(f"Processing {name}..."):
            annotated, record, images = pipe.process_image(image, cfg, out_dir=out_dir)
    except ModuleError as e:
        st.error(friendly_error(str(e)))
        return None
    return {"kind": "image", "name": name, "cfg": cfg, "out_dir": str(out_dir),
            "annotated": annotated, "record": record, "images": images}


def run_video(pipe: Pipeline, cfg: Config, upload) -> Optional[dict]:
    if upload is not None:
        name = upload.name
        out_dir = run_dir(cfg, name)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"input{Path(name).suffix.lower()}"
        path.write_bytes(upload.getvalue())
    else:
        name, path = cfg.sample_video.name, cfg.sample_video
        out_dir = run_dir(cfg, name)
    problem = check_video(path)
    if problem:
        if upload is not None:
            path.unlink(missing_ok=True)
            out_dir.rmdir()  # created just for this upload; nothing else in it
        st.error(f"Could not process **{name}**: {problem}. The file may be corrupt or use an unsupported "
                 "codec; try an H.264 MP4.")
        return None

    bar = st.progress(0.0, text=f"Processing {name}...")
    preview = st.empty()
    last = {"t": 0.0}

    def on_progress(done: int, total: int, record: dict) -> None:
        m = record["metrics"]
        bar.progress(min(1.0, done / max(1, total)),
                     text=f"Frame {done}/{total} (source frame {record['frame_index']}): "
                          f"{m.get('object_count', 0)} objects, {m.get('fps') or 0:.1f} fps")

    def on_preview(annotated: np.ndarray, record: dict) -> None:
        now = time.perf_counter()
        if now - last["t"] >= PREVIEW_INTERVAL_SEC:
            last["t"] = now
            preview.image(rgb(annotated), caption="Live preview (refreshes every 0.5 s)", width="stretch")

    try:
        video_path, records, samples = pipe.process_video(path, out_dir, progress_cb=on_progress, cfg=cfg,
                                                          preview_cb=on_preview)
    except ModuleError as e:
        st.error(friendly_error(str(e)))
        return None
    finally:
        bar.empty()
        preview.empty()
        if upload is not None:
            path.unlink(missing_ok=True)  # the copy was only needed for decoding
    if not records:
        st.warning(f"No frames were processed from **{name}**. Is the start time "
                   f"({cfg.video_start_sec:.0f} s) past the end of the video?")
        return None
    return {"kind": "video", "name": name, "cfg": cfg, "out_dir": str(out_dir), "video_path": video_path,
            "records": records, "samples": samples, "summary": pipe.last_video_summary}


# --- displaying ---------------------------------------------------------------------------

def show_errors(errors: dict[str, str]) -> None:
    for msg in errors.values():
        st.error(friendly_error(msg))


def downloads(files: list[tuple[str, Optional[str], str]], key: str) -> None:
    st.subheader("Downloads")
    files = [(label, path, mime) for label, path, mime in files if path and Path(path).is_file()]
    cols = st.columns(max(1, len(files)))
    for col, (label, path, mime) in zip(cols, files):
        col.download_button(label, Path(path).read_bytes(), file_name=Path(path).name, mime=mime,
                            key=f"dl_{key}_{label}", width="stretch", on_click="ignore")  # no rerun
    st.caption(f"Saved in {Path(files[0][1]).parent if files else 'outputs/'}")


def show_detections(detections: list[dict], cfg: Config, what: str = "this image") -> None:
    if detections:
        st.dataframe(detection_rows(detections), width="stretch", hide_index=True)
    elif cfg.enable_objects:
        st.info(f"No objects detected in {what} at confidence >= {cfg.yolo_conf:.2f}. "
                "Try lowering the confidence slider.")
    else:
        st.info("YOLO object detection is turned off.")


def show_preprocessing(images: dict) -> None:
    cols = st.columns(3)
    for col, key, cap in zip(cols, ("resized", "gray", "enhanced"),
                             ("Resized (displayed frame)", "Grayscale", "CLAHE enhanced")):
        if key in images:
            col.image(rgb(images[key]), caption=cap, width="stretch")


def show_segmentation(images: dict, record: dict, cfg: Config, mask_key: str = "mask") -> None:
    if not cfg.enable_segmentation:
        st.info("Segmentation is turned off.")
        return
    if "edges" not in images:
        st.info("Segmentation did not run; see the errors above.")
        return
    cols = st.columns(3)
    for col, key, cap in zip(cols, ("edges", mask_key, "contours"),
                             ("Canny edges", f"Threshold mask ({cfg.threshold_method})", "Contours")):
        col.image(rgb(images[key]), caption=cap, width="stretch")
    if "contour_count" in record["metrics"]:
        st.caption(f"{record['metrics']['contour_count']} contours above {cfg.min_contour_area} px². "
                   "Classical segmentation: masks are intensity regions, not semantic object masks.")


def show_hog(record: dict, images: dict, cfg: Config) -> None:
    m = record["metrics"]
    if not cfg.enable_hog:
        st.info("HOG is turned off.")
        return
    if "hog_source" not in m or "hog_window" not in images:
        st.info("HOG did not run; see the errors above.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("HOG source", HOG_SOURCE_LABELS.get(m["hog_source"], m["hog_source"]))
    c2.metric("Descriptor length", m["hog_descriptor_length"])
    conf = m["hog_roi_confidence"]
    c3.metric("ROI confidence", "n/a" if conf is None else f"{conf:.2f}")
    st.caption(f"Reason: {m['hog_source_reason']}. ROI (x1, y1, x2, y2) = {tuple(m['hog_roi'])}; "
               f"padding (top, bottom, left, right) = {tuple(m['hog_padding'])} px to keep the aspect ratio. "
               "HOG is a separate classical descriptor, not what YOLO uses internally.")
    w1, w2 = st.columns(2)
    w1.image(images["hog_window"], caption="Padded HOG window", width=192)
    if "hog_visualization" in images:
        w2.image(images["hog_visualization"], caption="HOG visualization", width=192)


def show_ocr_text(text: str, m: dict, cfg: Config) -> None:
    if not cfg.enable_ocr:
        st.info("OCR is turned off.")
    elif "ocr" in m.get("errors", {}):
        st.info("OCR did not run; see the error above.")
    elif text:
        st.caption(f"{m['ocr_word_count']} words at confidence >= {cfg.ocr_min_conf:.0f} "
                   f"(mean {m['ocr_mean_confidence']}). OCR output may be incomplete or wrong.")
        st.text(text)
    else:
        st.info("No text found." + (" Tesseract only produced low-confidence fragments, which were discarded."
                                    if m.get("ocr_word_ratio") else ""))


def show_image_result(res: dict) -> None:
    record, images, cfg = res["record"], res["images"], res["cfg"]
    m = record["metrics"]
    show_errors(m["errors"])

    left, right = st.columns([3, 2])
    with left:
        st.image(rgb(res["annotated"]), width="stretch",
                 caption=f"{res['name']}: objects (blue), faces (green), HOG ROI (red), OCR words "
                         "(green/yellow/red by confidence)")
        st.caption("Face boxes mark face-like regions only; no identity recognition is performed. "
                   "Labels are model predictions.")
    with right:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Objects", m.get("object_count", 0))
        c2.metric("Faces", m.get("face_count", 0))
        c3.metric("Time", f"{m['processing_ms']:.0f} ms")
        c4.metric("FPS", f"{m['fps']:.2f}" if m.get("fps") else "n/a")
        if "yolo_device" in m:
            st.caption(f"YOLO device: {m['yolo_device']}"
                       + (f" ({m['yolo_device_note']})" if m.get("yolo_device_note") else ""))
        if cfg.enable_faces and not record["faces"] and "face_detection" not in m["errors"]:
            st.info("No faces detected.")
        show_detections(record["detections"], cfg)
        with st.expander("Time per module"):
            st.dataframe([{"module": k, "ms": v} for k, v in m.get("timings_ms", {}).items()], hide_index=True)

    tabs = st.tabs(["Preprocessing", "Segmentation", "HOG", "Motion / flow", "OCR", "Record (JSON)"])
    with tabs[0]:
        show_preprocessing(images)
    with tabs[1]:
        show_segmentation(images, record, cfg)
    with tabs[2]:
        show_hog(record, images, cfg)
    with tabs[3]:
        st.info("Motion and optical flow compare consecutive frames, so they run on videos only. "
                "Switch the input type to Video.")
    with tabs[4]:
        show_ocr_text(record["ocr_text"], m, cfg)
        if "ocr_binary" in images and record["ocr_text"]:
            st.image(images["ocr_binary"], caption="Binarised image given to Tesseract", width="stretch")
    with tabs[5]:
        st.json(record, expanded=False)

    a = record["artifacts"]
    downloads([("Annotated image", a.get("annotated"), "image/jpeg"),
               ("Records JSON", a.get("records_json"), "application/json"),
               ("Frames CSV", a.get("frames_csv"), "text/csv"),
               ("Detections CSV", a.get("detections_csv"), "text/csv")], key="image")


def show_video_result(res: dict) -> None:
    records, samples, summary, cfg = res["records"], res["samples"], res["summary"], res["cfg"]
    if summary["error_counts"]:
        st.warning("Some modules failed on some frames (the others kept running): "
                   + ", ".join(f"{MODULE_NAMES.get(k, k)} on {n} frame(s)" for k, n in summary["error_counts"].items()))
        first = next(r["metrics"]["errors"] for r in records if r["metrics"].get("errors"))
        show_errors(first)
    show_errors({k: v for k, v in summary["run_errors"].items()})

    left, right = st.columns([3, 2])
    with left:
        if res["video_path"]:
            st.video(res["video_path"])
        else:
            st.error("The annotated video could not be written; results below are still valid.")
        st.caption("Track IDs (#), motion regions (thin orange), faces (green), OCR words. Face boxes are "
                   "face-like regions only; labels are model predictions.")
    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames processed", summary["frames_processed"])
        c2.metric("Processing FPS", f"{summary['processing_fps']:.2f}" if summary["processing_fps"] else "n/a")
        c3.metric("Mean frame time", f"{summary['mean_frame_ms']:.0f} ms" if summary["mean_frame_ms"] else "n/a")
        c4, c5, c6 = st.columns(3)
        c4.metric("Track IDs", summary["unique_track_ids"])
        c5.metric("Frames with motion", summary["frames_with_motion"])
        c6.metric("OCR frames with text", f"{summary['ocr_frames_with_text']}/{summary['ocr_frames']}")
        s = summary["settings"]
        st.caption(f"Processed every {s['frame_stride']} frame(s) from {s['video_start_sec']:.0f} s "
                   f"(max {s['max_frames']}); the output plays at {summary['output_fps']:.1f} fps. "
                   f"Took {summary['elapsed_sec']:.0f} s on {records[0]['metrics'].get('yolo_device', 'cpu')}.")
        classes = class_rows(records)
        if classes:
            st.dataframe(classes, width="stretch", hide_index=True)
        else:
            show_detections([], cfg, "the processed frames")

    # Sample frames carry the preprocessing / segmentation / HOG / flow images.
    sample_frames = sorted({int(k.split("_")[1]) for k in samples})
    by_index = {r["frame_index"]: r for r in records}
    pick = None
    if sample_frames:
        pick = st.selectbox("Sample frame for the tabs below", sample_frames, key="sample_pick",
                            format_func=lambda i: f"frame {i} ({by_index[i]['timestamp_sec']:.1f} s)")
    imgs = {k.split("_", 2)[2]: v for k, v in samples.items() if pick is not None and int(k.split("_")[1]) == pick}
    rec = by_index.get(pick, records[-1])
    tabs = st.tabs(["Detections", "Preprocessing", "Segmentation", "HOG", "Motion / flow", "OCR", "Records (JSON)"])

    with tabs[0]:
        tracks = track_rows(records)
        if tracks:
            st.markdown("**Tracks** (one row per ID; an ID persisting across frames is temporal tracking)")
            st.dataframe(tracks, width="stretch", hide_index=True)
        elif cfg.enable_objects and cfg.enable_tracking:
            st.info("No confirmed tracks. Try a lower confidence or a longer run.")
        st.markdown(f"**Detections in frame {rec['frame_index']}**")
        if "annotated" in imgs:
            st.image(rgb(imgs["annotated"]), width="stretch")
        show_detections(rec["detections"], cfg, "this frame")
    with tabs[1]:
        if imgs:
            show_preprocessing(imgs)
        else:
            st.info("No sample frames.")
    with tabs[2]:
        show_segmentation(imgs, rec, cfg, mask_key="threshold_mask")
    with tabs[3]:
        show_hog(rec, imgs, cfg)
    with tabs[4]:
        show_motion(records, imgs, rec, cfg)
    with tabs[5]:
        ocr_recs = [r for r in records if r["metrics"].get("ocr_ran")]
        if not cfg.enable_ocr:
            st.info("OCR is turned off.")
        elif not any(r["ocr_text"] for r in ocr_recs):
            st.info(f"No text found in the {len(ocr_recs)} OCR frames (every {cfg.ocr_every_n}th processed frame).")
        for r in ocr_recs:
            if r["ocr_text"]:
                st.markdown(f"**Frame {r['frame_index']} ({r['timestamp_sec']:.1f} s)**, "
                            f"{r['metrics']['ocr_word_count']} words")
                st.text(r["ocr_text"])
    with tabs[6]:
        st.json(summary, expanded=False)
        st.caption("Full per-frame records: download records.json below.")

    o = summary["outputs"]
    downloads([("Annotated video", res["video_path"], "video/mp4"),
               ("Records JSON", o.get("records_json"), "application/json"),
               ("Frames CSV", o.get("frames_csv"), "text/csv"),
               ("Detections CSV", o.get("detections_csv"), "text/csv"),
               ("Summary JSON", o.get("summary_json"), "application/json")], key="video")


def show_motion(records: list[dict], imgs: dict, rec: dict, cfg: Config) -> None:
    if not cfg.enable_motion:
        st.info("Motion analysis is turned off.")
        return
    c1, c2 = st.columns(2)
    if "motion_mask" in imgs:
        c1.image(imgs["motion_mask"], caption="MOG2 foreground mask (shadows removed)", width="stretch")
    if "flow" in imgs:
        c2.image(rgb(imgs["flow"]), caption="Farneback optical flow (arrows)" if cfg.enable_optical_flow
                 else "Optical flow off", width="stretch")
    m = rec["metrics"]
    st.caption(f"Frame {rec['frame_index']}: {len(rec['motion_regions'])} motion regions, foreground "
               f"{100 * (m.get('foreground_ratio') or 0):.1f}%, mean flow {m.get('mean_flow', 0):.2f} px/frame. "
               "Background subtraction measures foreground change; optical flow measures apparent pixel motion.")
    series = [{"time_sec": r["timestamp_sec"], "foreground_%": 100 * (r["metrics"].get("foreground_ratio") or 0),
               "mean_flow_px": r["metrics"].get("mean_flow") or 0} for r in records]
    st.line_chart(series, x="time_sec", y=["foreground_%", "mean_flow_px"])
    if not any(r["motion_regions"] for r in records):
        st.info("No motion regions found. A static scene, or a threshold (motion_min_area) too high.")


# --- page ---------------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="AI Smart Surveillance", layout="wide")
    st.title("AI Smart Surveillance and Object Detection")
    pipe = get_pipeline()
    s = sidebar(pipe)

    if s["start"]:
        cfg = run_config(pipe.cfg, s)
        st.session_state.pop("result", None)
        with get_run_lock():
            res = run_image(pipe, cfg, s["upload"]) if s["mode"] == "Image" else run_video(pipe, cfg, s["upload"])
        if res is not None:
            st.session_state["result"] = res

    res = st.session_state.get("result")
    if res is None:
        if not s["start"]:
            st.info("Choose an image or video (or use the sample), set the options in the sidebar and press **Start**.")
        return
    if res["kind"] != s["mode"].lower():
        st.caption(f"Showing the last {res['kind']} result. Press **Start** to process a {s['mode'].lower()}.")
    if res["kind"] == "image":
        show_image_result(res)
    else:
        show_video_result(res)


if __name__ == "__main__":
    main()
