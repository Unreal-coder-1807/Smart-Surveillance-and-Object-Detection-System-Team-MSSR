"""Build docs/project_report.docx (handbook section 13 outline) with python-docx.

Every number comes from the code (config.py), docs/test_results.md, or files in outputs/
and screenshots/. Information the repository does not contain is marked TODO (highlighted).

    python docs/build_report.py

Run `python tests/acceptance.py` first so outputs/acceptance/ is current.
"""

from __future__ import annotations

import io
import json
import re
import statistics
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import Config  # noqa: E402

CFG = Config()
OUT = ROOT / "outputs"
ACC = OUT / "acceptance"
SHOTS = ROOT / "screenshots"
REPORT = ROOT / "docs" / "project_report.docx"


# --- evidence ---------------------------------------------------------------------------

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def first(rec):
    return rec[0] if isinstance(rec, list) else rec


ACC_RESULTS = load_json(ACC / "results.json") or {}
ENV = ACC_RESULTS.get("environment", {})
TESTS = ACC_RESULTS.get("results", {})
IMG_REC = first(load_json(ACC / "image_jpg" / "records.json") or [{}])
TEXT_REC = first(load_json(ACC / "text" / "records.json") or [{}])
VID_SUMMARY = load_json(ACC / "video" / "summary.json") or {}
VID_RECS = load_json(ACC / "video" / "records.json") or []
PYTEST_SUMMARY = (ACC / "pytest_summary.txt").read_text(encoding="utf-8").strip() \
    if (ACC / "pytest_summary.txt").is_file() else None


def video_run_stats(name: str):
    recs = load_json(OUT / "video" / name / "records.json")
    if not recs:
        return None
    fg = [r["metrics"]["foreground_ratio"] for r in recs[1:]]
    return {"frames": len(recs), "fg_median": statistics.median(fg)}


def dod_rows() -> list[tuple[str, str, str]]:
    """Definition-of-done evidence table from docs/test_results.md."""
    text = (ROOT / "docs" / "test_results.md").read_text(encoding="utf-8")
    part = text.split("## Definition of done", 1)[-1].split("## Still failing", 1)[0]
    rows = []
    for line in part.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] not in ("Item", "---") and not cells[0].startswith("-"):
            rows.append((cells[0], cells[1].replace("*", ""), cells[2]))
    return rows


# --- document helpers -------------------------------------------------------------------

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
for sec in doc.sections:
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)

TODOS: list[str] = []


def para(text: str = "", bold_lead: str | None = None, style: str | None = None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        p.add_run(bold_lead).bold = True
    _add_runs(p, text)
    return p


def _add_runs(p, text: str):
    """Plain text, with `code` spans in a monospace font and TODO: ... highlighted."""
    for chunk in re.split(r"(`[^`]+`|TODO:.*?(?:\.(?=\s|$)|$))", text):
        if not chunk:
            continue
        if chunk.startswith("`"):
            r = p.add_run(chunk[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        elif chunk.startswith("TODO:"):
            r = p.add_run(chunk)
            r.bold = True
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            TODOS.append(chunk)
        else:
            p.add_run(chunk)


def bullet(text: str, lead: str | None = None):
    return para(text, lead, style="List Bullet")


def numbered(text: str, lead: str | None = None):
    return para(text, lead, style="List Number")


def todo(text: str):
    return para(f"TODO: {text.rstrip('.')}.")


def table(header: list[str], rows: list[list], widths: list[float] | None = None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = ""
        t.rows[0].cells[i].paragraphs[0].add_run(h).bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            _add_runs(cells[i].paragraphs[0], str(v))
    for row in t.rows:
        for i, c in enumerate(row.cells):
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
            if widths:
                c.width = Cm(widths[i])
    doc.add_paragraph()
    return t


FIG = [0]


def figure(path: Path, caption: str, width_cm: float = 15.5):
    if not path.is_file():
        todo(f"missing figure {path.relative_to(ROOT).as_posix()}")
        return
    img = Image.open(path).convert("RGB")
    img.thumbnail((1800, 1800))  # embed a reduced JPEG copy; the original file is untouched
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    buf.seek(0)
    doc.add_picture(buf, width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True  # keep the caption on the same page
    FIG[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Figure {FIG[0]}. ")
    r.bold = True
    r.font.size = Pt(9)
    _add_runs(p, caption)
    for r in p.runs[1:]:
        r.font.size = Pt(9)
        r.italic = True


def h(text: str, level: int = 1):
    doc.add_heading(text, level=level)


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# --- title page -------------------------------------------------------------------------

t = doc.add_heading("AI-Powered Smart Surveillance and Object Detection System", 0)
para("Project report: academic prototype")
todo("team name, member names and student IDs")
todo("course, institution and supervisor")
para(f"Report generated: {date.today().isoformat()} from the repository state "
     f"({ENV.get('yolo_weights', 'yolov8n.pt')}, Python {ENV.get('python', '?')}).")
para("Specification: AI-Powered Smart Surveillance and Object Detection System, Implementation "
     "Handbook v1.0 (not included in the repository). Test evidence: `docs/test_results.md`.")
doc.add_page_break()

# --- 1. Abstract and problem statement --------------------------------------------------

h("1. Abstract and problem statement")
n_pass = sum(1 for r in TESTS.values() if r.get("pass"))
para(
    "Video surveillance produces more footage than people can watch, and most of it is routine. "
    "Classical image processing and pretrained deep-learning detectors can pre-process that footage "
    "and point a human reviewer at frames with people, objects, motion or readable text. "
    "This project builds a Python academic prototype that does this for a single image or video file."
)
para(
    "The system accepts an image or video, resizes and enhances it, segments it with Canny edges and "
    "an adaptive threshold, computes a HOG descriptor, detects face-like regions with a Haar cascade "
    "and common objects with a pretrained YOLOv8n model, marks motion with MOG2 background subtraction "
    "and Farneback optical flow, keeps object identities across frames with ByteTrack, and reads text "
    "with Tesseract OCR. A Streamlit dashboard runs everything through one pipeline, shows annotated "
    "output with counts, labels, confidences and extracted text, and saves the annotated image or "
    "video plus JSON and CSV results."
)
para(
    f"All eight handbook acceptance tests (T01–T08) passed ({n_pass}/{len(TESTS)}) in an automated run "
    f"on a CPU-only Windows machine. The prototype detects; it does not recognise identities, "
    f"infer intent or detect threats."
)

# --- 2. Objectives and scope ------------------------------------------------------------

h("2. Objectives and scope")
para("Objectives (handbook section 1):")
for o in [
    "Accept an image or video file and apply image enhancement and analysis modules.",
    "Detect faces and common objects, identify motion, track objects across frames and extract visible text.",
    "Present annotated results, counts, labels, confidences and text in a simple dashboard.",
    "Save at least one annotated image or video and a machine-readable results file.",
]:
    bullet(o)
para("In scope (P0 and P1, implemented):", None)
bullet("Image and video input; preprocessing; edge and threshold segmentation; HOG; Haar faces; "
       "YOLO detection; MOG2 background subtraction; optical flow; tracking; OCR; dashboard; output saving.")
bullet("Configurable confidence threshold, class filter, module toggles, frame stride, FPS and count "
       "display, module-named error messages, sample media, downloadable CSV and JSON.")
para("Out of scope (handbook P2 and section 2): custom training, identity recognition, threat or intent "
     "detection, webcam input (optional in the handbook, not implemented), multi-camera support, "
     "persistent database, alerting, deployment and GPU optimisation.")

# --- 3. Architecture --------------------------------------------------------------------

h("3. System architecture and processing workflow")
para("The application has one entry point, `streamlit run app.py`. The dashboard calls one "
     "`Pipeline` object (`pipeline.py`), which calls one module per capability in `modules/`. "
     "Modules do not depend on Streamlit. All thresholds, paths and toggles live in the `Config` "
     "dataclass (`config.py`).")
table(["Layer", "File(s)", "Responsibility"], [
    ["Dashboard", "app.py", "Input, settings, Start, progress, result tabs, downloads"],
    ["Pipeline", "pipeline.py", "Runs enabled modules per frame, builds the per-frame record, isolates module errors, saves outputs"],
    ["Modules", "modules/preprocessing.py, segmentation.py, features.py, face_detection.py, object_detection.py, tracking.py, motion.py, ocr.py", "One computer-vision capability each"],
    ["Utilities", "utils/drawing.py, utils/io_utils.py", "Overlays; image/video I/O, H.264 writing, JSON/CSV serialisation"],
    ["Configuration", "config.py", "Config dataclass shared by all layers"],
], [3, 6, 7.5])

para("Per-frame workflow (`Pipeline._analyze`):", None)
for s in [
    f"Validate the BGR frame and resize it to fit {CFG.max_width}×{CFG.max_height}, keeping the aspect ratio. "
    "All boxes refer to this displayed frame. The input frame is never modified; overlays are drawn on a copy.",
    "Convert to grayscale and enhance with CLAHE.",
    "Segmentation: Gaussian blur, Canny edges, adaptive threshold mask, external contours.",
    "Haar face detection on the grayscale frame.",
    "YOLO detection (images) or YOLO + ByteTrack tracking (video).",
    "HOG on the highest-confidence person box, or the whole frame if there is none.",
    "Video only: MOG2 foreground mask, motion regions and Farneback optical flow.",
    "OCR on the original-resolution frame (every frame for images, every Nth processed frame for video); "
    "word boxes are scaled into the displayed frame.",
    "Draw overlays and append the per-frame record (plain Python values) with timings and errors.",
]:
    numbered(s)
para("Each module call is wrapped at the pipeline boundary. If a module raises, the error is stored as "
     "`[module_name] ErrorType: message` in `metrics.errors`, shown in the dashboard, and the other "
     "modules still run. Models (YOLO, Haar cascade, Tesseract path) load once per server session via "
     "`st.cache_resource`; a new MOG2 model and a reset tracker are created for each video.")
para("Per-frame record fields: `frame_index`, `timestamp_sec`, `detections` (class, confidence, box, "
     "track_id), `faces`, `motion_regions` (box, area), `ocr_text`, `metrics` (timings, FPS, counts, "
     "errors) and `artifacts` (saved file paths).")

# --- 4. Tools and environment -----------------------------------------------------------

h("4. Tools, libraries and environment")
table(["Item", "Version / value"], [[k, v] for k, v in ENV.items()], [5, 11])
table(["Library", "Used for"], [
    ["OpenCV (opencv-python < 5)", "Image I/O, resize, CLAHE, Canny, thresholds, contours, Haar cascade, MOG2, Farneback flow, drawing"],
    ["scikit-image", "HOG descriptor and visualisation (`skimage.feature.hog`)"],
    ["Ultralytics + PyTorch (CPU)", "Pretrained YOLOv8n detection; ByteTrack tracking via `model.track(persist=True)`"],
    ["pytesseract + Tesseract engine", "OCR with word-level confidences"],
    ["imageio-ffmpeg", "H.264 encoding of the annotated video so browsers can play it"],
    ["Streamlit", "Dashboard"],
    ["pandas, NumPy", "Result tables and arrays"],
    ["pytest", "Unit, integration and app tests"],
], [5, 11])
para("All Python packages are pinned to the tested versions in `requirements.txt`. The YOLO weights "
     "(`yolov8n.pt`, COCO, 80 classes) are downloaded by `python download_weights.py`; no custom "
     "training was done. Processing runs on CPU (CUDA is used automatically if available, with a "
     "fallback to CPU).")

# --- 5. Modules -------------------------------------------------------------------------

h("5. Implementation of each required module")
im = IMG_REC.get("metrics", {})


def module(title, file, what, params, evidence):
    h(title, 2)
    para(what, "Method: ")
    para(params, "Settings (config.py): ")
    para(evidence, "Observed: ")
    para(f"`{file}`", "Code: ")


module("5.1 Image processing", "modules/preprocessing.py",
       "Validate the input, resize with aspect ratio preserved, convert BGR to grayscale, enhance with "
       "CLAHE (contrast-limited adaptive histogram equalisation).",
       f"max size {CFG.max_width}×{CFG.max_height}; CLAHE clip limit {CFG.clahe_clip_limit}, tile grid {CFG.clahe_tile_grid}.",
       TESTS.get("T01", {}).get("pipeline", "TODO: run tests/acceptance.py."))
module("5.2 Segmentation", "modules/segmentation.py",
       "Gaussian blur, Canny edge detection, adaptive Gaussian threshold (Otsu and fixed binary are "
       "selectable), external contours above a minimum area. These are classical masks, not semantic "
       "object masks.",
       f"blur {CFG.blur_kernel}×{CFG.blur_kernel}; Canny {CFG.canny_low}/{CFG.canny_high}; threshold "
       f"'{CFG.threshold_method}', block {CFG.adaptive_block_size}, C {CFG.adaptive_c}; min contour area "
       f"{CFG.min_contour_area} px².",
       TESTS.get("T02", {}).get("pipeline", "").split("; HOG")[0] + ".")
module("5.3 Feature extraction (HOG)", "modules/features.py",
       "HOG descriptor with scikit-image on a fixed 64×128 window. The region of interest is the "
       "highest-confidence YOLO person box (whole frame if none), padded to the window's aspect ratio "
       "so shapes are not stretched. HOG is a separate classical module; YOLO does not use it.",
       f"window {CFG.hog_window}; {CFG.hog_orientations} orientations; {CFG.hog_pixels_per_cell} px per cell; "
       f"{CFG.hog_cells_per_block} cells per block (descriptor length 3780).",
       f"sample image: source '{im.get('hog_source')}' (person confidence {im.get('hog_roi_confidence')}), "
       f"descriptor length {im.get('hog_descriptor_length')}, visualisation produced.")
module("5.4 Face detection (Haar cascade)", "modules/face_detection.py",
       "OpenCV `haarcascade_frontalface_default.xml` on the grayscale frame. Finds face-like regions "
       "only; there is no identity recognition.",
       f"scale factor {CFG.haar_scale_factor}; min neighbours {CFG.haar_min_neighbors}; min size {CFG.haar_min_size}.",
       TESTS.get("T03", {}).get("pipeline", ""))
module("5.5 Object detection (YOLO)", "modules/object_detection.py",
       "Ultralytics pretrained YOLOv8n on the resized frame, so boxes are already in displayed-frame "
       "coordinates. Each detection keeps class name, confidence and box. A class filter limits the "
       "COCO classes kept.",
       f"confidence {CFG.yolo_conf} (slider in the app); IoU {CFG.yolo_iou}; device '{CFG.yolo_device}'.",
       TESTS.get("T04", {}).get("pipeline", ""))
module("5.6 Motion detection", "modules/motion.py",
       "One MOG2 background subtractor per video. Shadow pixels (value 127) are removed by thresholding, "
       "then morphological opening and closing clean the mask; external contours above a minimum area "
       "become motion regions. Dense Farneback optical flow between consecutive frames is computed at "
       "half resolution, scaled back, and drawn as arrows on a grid.",
       f"history {CFG.mog2_history}, var threshold {CFG.mog2_var_threshold}, shadows on, kernel "
       f"{CFG.morph_kernel}, min area {CFG.motion_min_area} px²; flow scale {CFG.flow_scale}, levels "
       f"{CFG.flow_levels}, window {CFG.flow_winsize}, arrow step {CFG.flow_step} px.",
       TESTS.get("T05", {}).get("pipeline", ""))
module("5.7 Tracking (ByteTrack)", "modules/tracking.py",
       "Ultralytics `model.track(persist=True, tracker=\"bytetrack.yaml\")` on consecutive processed "
       "frames, with its own YOLO instance so image detection never disturbs a video's tracks. "
       "IDs are drawn as `#id class conf` with a trail of recent box centres. The tracker is reset "
       "for every video.",
       f"tracker '{CFG.tracker_config}'; trail length {CFG.track_trail_len} points.",
       TESTS.get("T06", {}).get("pipeline", ""))
module("5.8 OCR (Tesseract)", "modules/ocr.py",
       "Grayscale, upscale (until the long side reaches the limit), denoise, illumination flattening "
       "(divide by a morphological-close background estimate), Otsu binarisation, then "
       "`pytesseract.image_to_data` for words with confidences. Text is reported only if enough of the "
       "words are confident; otherwise it is suppressed as noise.",
       f"language '{CFG.ocr_lang}', page segmentation mode {CFG.ocr_psm}; upscale ≤ {CFG.ocr_upscale}× to "
       f"{CFG.ocr_max_side} px; denoise '{CFG.ocr_denoise}' (images) / '{CFG.ocr_video_denoise}' (video); "
       f"word confidence ≥ {CFG.ocr_min_conf:.0f}; accepted if ≥ {CFG.ocr_min_word_ratio:.0%} of words "
       f"are confident; video OCR every {CFG.ocr_every_n} processed frames.",
       TESTS.get("T07", {}).get("pipeline", "").split("; e.g.")[0] + ".")

h("5.9 Output saving", 2)
para("Each run writes to its own folder (the app uses `outputs/app/<timestamp>_<name>/`):")
bullet("images: `annotated.jpg`, `enhanced.png`, `edges.png`, `mask.png`, `contours.jpg`, "
       "`hog_visualization.png`, `ocr_binary.png`;")
bullet("video: `annotated.mp4` (H.264, at source fps / stride) and three sample frames with their "
       "intermediate images;")
bullet("results: `records.json` (per-frame records), `frames.csv` (one row per frame), `detections.csv` "
       "(one row per object, face or motion box) and, for video, `summary.json`.")

# --- 6. Dashboard -----------------------------------------------------------------------

h("6. Dashboard design and integrated application workflow")
para("The sidebar holds every input; the main area shows results. A run starts only when Start is "
     "pressed, and results stay on screen while the user changes tabs or downloads files.")
table(["Area", "Contents"], [
    ["Sidebar: input", "Image or Video; file upload (JPG, PNG, BMP, WEBP, TIFF; MP4, AVI, MOV, MKV, M4V, WEBM); empty upload uses the sample"],
    ["Sidebar: settings", "YOLO confidence slider, class filter, toggles for segmentation, YOLO, Haar, HOG, OCR; for video also tracking, motion, optical flow, frame stride, max frames, start time, OCR interval"],
    ["Progress", "Progress bar and a live annotated preview (video)"],
    ["Image result", "Annotated image; metrics Objects, Faces, Time, FPS; detection table (class, confidence, box); tabs Preprocessing, Segmentation, HOG, Motion / flow, OCR, Record (JSON); 4 downloads"],
    ["Video result", "Video player; summary metrics (frames processed, processing FPS, mean frame time, track IDs, frames with motion, OCR frames with text); class table; sample-frame selector; tabs Detections, Preprocessing, Segmentation, HOG, Motion / flow, OCR, Records (JSON); 5 downloads"],
    ["Messages", "Friendly errors for unreadable files, a warning when no frames are processed, and per-module errors named `[module] Type: message`"],
], [4, 12.5])
para("Integrated workflow (handbook section 1.1): launch the app → choose image or video → keep or "
     "change settings → Start → inspect the annotated output and results → download the annotated "
     "file and JSON/CSV results.")

# --- 7. Testing -------------------------------------------------------------------------

h("7. Testing methodology and observed outputs")
para("Three levels of testing were used:")
bullet("`python tests/test_environment.py` checks that every dependency imports, the Haar cascade "
       "loads, Tesseract is reachable and the YOLO weights are cached.", "Environment: ")
bullet("`python -m pytest` runs unit and integration tests per module, the full pipeline (image, both "
       "videos, module-failure isolation, state reset between videos) and the real `app.py` driven "
       "headlessly with Streamlit AppTest, including corrupt uploads. "
       + (f"Latest run: {PYTEST_SUMMARY}." if PYTEST_SUMMARY else "TODO: record the pytest result."),
       "Automated tests: ")
bullet("`python tests/acceptance.py` runs handbook tests T01–T08 through the pipeline, the real app "
       "(AppTest in a fresh process) and a cold `streamlit run app.py`, and writes "
       "`docs/test_results.md`. Pass criteria are written into that file before results are judged.",
       "Acceptance: ")
para(f"Acceptance run: {ACC_RESULTS.get('started', '?')}, result {n_pass}/{len(TESTS)} passed.", None)
table(["ID", "Test", "Observed (pipeline)", "Result"],
      [[k, v.get("input", ""), v.get("pipeline", "").split("Saved")[0].strip(), "PASS" if v.get("pass") else "FAIL"]
       for k, v in TESTS.items()], [1.2, 3.5, 10.3, 1.5])
para("Failure isolation was tested by forcing each module to raise. The other modules still produced "
     "output, and the error was recorded with the module name:")
for n in ("fail_face_detection", "fail_object_detection", "fail_ocr"):
    rec = first(load_json(OUT / "pipeline" / n / "records.json") or [{}])
    m = rec.get("metrics", {})
    if m:
        bullet(f"`{list(m.get('errors', {}).values())}`; objects {m.get('object_count')}, faces {m.get('face_count')}.")
para("Not measured: detection accuracy (precision, recall, mAP) against labelled ground truth. The "
     "handbook requires observable outputs, not accuracy figures, and no labelled data was used.")
todo("add a small manual accuracy check if the course requires one")

# --- 8. Results -------------------------------------------------------------------------

h("8. Results with screenshots and sample detections")
h("8.1 Processing time (CPU)", 2)
tm = im.get("timings_ms", {})
vm = VID_SUMMARY.get("mean_module_ms", {})
rows = [[k, f"{tm.get(k, '–')}", f"{vm.get(k, '–')}"] for k in
        ["preprocessing", "segmentation", "face_detection", "object_detection", "tracking", "features", "motion", "ocr"]]
rows.append(["total per frame", f"{im.get('processing_ms', '–')}", f"{VID_SUMMARY.get('mean_frame_ms', '–')}"])
table(["Module", "Sample image (ms)", "Video, mean per processed frame (ms)"], rows, [5, 4.5, 6.5])
st = VID_SUMMARY.get("settings", {})
para(f"Video run: `sample_video_2.mp4` from {st.get('video_start_sec')} s, {VID_SUMMARY.get('frames_processed')} "
     f"processed frames at stride {st.get('frame_stride')}, {VID_SUMMARY.get('processing_fps')} processed "
     f"frames/s overall; OCR ran on {VID_SUMMARY.get('ocr_frames')} frames (every {st.get('ocr_every_n')}), "
     f"which dominates its mean time. Output video plays at {VID_SUMMARY.get('output_fps', 0):.1f} fps.")
h("8.2 Sample detections", 2)
dets = ", ".join(f"{d['class_name']} {d['confidence']:.2f}" for d in IMG_REC.get("detections", []))
para(f"Sample image: {dets}; {len(IMG_REC.get('faces', []))} face region. OCR ran but its text was "
     f"suppressed (word ratio {im.get('ocr_word_ratio')} below {CFG.ocr_min_word_ratio}), which is the "
     "intended behaviour on a scene without readable text.")
cls = Counter(d["class_name"] for r in VID_RECS for d in r["detections"])
para(f"Video run: {sum(cls.values())} detections over {len(VID_RECS)} frames ({', '.join(f'{k} {v}' for k, v in cls.items())}), "
     f"{VID_SUMMARY.get('unique_track_ids')} track IDs, longest track {VID_SUMMARY.get('longest_track_frames')} "
     f"consecutive frames, motion in {VID_SUMMARY.get('frames_with_motion')} frames, no module errors.")
tw = len(TEXT_REC.get("ocr_text", "").split())
para(f"Text page: {TEXT_REC.get('metrics', {}).get('ocr_word_count')} confident words, mean confidence "
     f"{TEXT_REC.get('metrics', {}).get('ocr_mean_confidence')}; {tw} words shown.")

h("8.3 Screenshots", 2)
figure(SHOTS / "01_dashboard.png", "Dashboard start screen: input type, upload, YOLO confidence and class filter.")
figure(SHOTS / "02_detection.jpg", "Integrated image result: YOLO boxes with class and confidence, Haar "
       "face-like regions and the HOG region of interest. TODO: state the source of this photo and the permission to use it.")
figure(SHOTS / "03_classical.png", "Classical pipeline on `assets/sample_image.jpg`, saved outputs of one "
       "`Pipeline.process_image` run: resized input, grayscale, CLAHE enhancement, Canny edges, adaptive threshold "
       "mask and the HOG visualization of the 64×128 person window (padded top and bottom to the window's "
       "shape). Assembled by `docs/make_classical_figure.py`; panels are only scaled (full frames halved, "
       "HOG doubled), keeping their aspect ratios. The black band at the bottom is part of the source image.")
figure(SHOTS / "04_ocr.png", "OCR: original page, binarised image, word boxes coloured by confidence and "
       "extracted text. TODO: state the source of this page.")
figure(SHOTS / "05_tracking.png", "Tracking on an overhead concourse, frames 10 and 14: IDs stay on the "
       "same people. Two people are labelled 'bird', which is a YOLO false positive from the overhead "
       "angle. The status bar shows motion 0 because these frames fall in the MOG2 warm-up. "
       "TODO: state the source of this video.")
figure(SHOTS / "06_motion.png", "Motion: MOG2 foreground mask with shadows removed (left) and Farneback "
       "optical flow arrows (right). Blobs are small because people are small in the overhead view and "
       "morphological opening removes thin parts.")
h("8.4 Output files from the acceptance run", 2)
figure(ACC / "T03_T04_annotated.jpg", "Annotated sample image saved by the pipeline (T03, T04).", 12)
figure(ACC / "T06_tracks_frame.jpg", "Annotated video frame with track IDs and trails (T06).", 14)

# --- 9. Limitations ---------------------------------------------------------------------

h("9. Limitations, ethical considerations and failure cases")
h("9.1 Technical limitations", 2)
s1, s2 = video_run_stats("sample_video"), video_run_stats("sample_video_2")
lims = [
    ("Faces: ", "Haar finds frontal face-like regions only. It misses small, turned or partly hidden faces "
               "and can fire on face-like patterns."),
    ("Objects: ", "YOLOv8n labels are model predictions on COCO classes. False positives and negatives "
                 "occur, for example people seen from above labelled 'bird' (Figure 5)."),
    ("Motion warm-up: ", "MOG2 needs a few frames to learn the background; in the acceptance video the first "
                        f"{next((i for i, r in enumerate(VID_RECS) if r['metrics'].get('foreground_ratio')), '?')} "
                        "processed frames show no foreground."),
    ("Moving camera: ", "MOG2 assumes a fixed camera. "
     + (f"On the handheld `sample_video.mp4` the median foreground is {pct(s1['fg_median'])} of the frame, "
        f"against {pct(s2['fg_median'])} on the fixed-camera `sample_video_2.mp4`, because the whole scene moves."
        if s1 and s2 else "")
     + " Lighting changes and shadows also trigger it."),
    ("Optical flow: ", "measures apparent image motion between frames, not physical motion or intent; it "
                      "is computed at half resolution for speed."),
    ("OCR: ", "curved, small, blurred or angled text reads poorly. On the sample page the curved bottom "
              "line ('conjugate gradients') is not recognised (T07 passes with 4 of 5 key phrases). The "
              "noise gate hides junk on scenes without text but can also hide weak real text; the "
              "unfiltered text is kept in the record as `raw_text`."),
    ("Speed: ", f"CPU only; about {VID_SUMMARY.get('processing_fps', '?')} processed video frames per second "
                "with OCR on every 15th frame. Defaults process every 2nd frame and at most "
                f"{CFG.max_frames} frames per run."),
    ("Scope: ", "one file at a time, one run at a time; no webcam, alerting, storage or multi-camera support."),
]
for lead, text in lims:
    bullet(text, lead)

h("9.2 Deviations from the handbook", 2)
for text in [
    "OCR adds illumination flattening before Otsu (the handbook lists grayscale, upscale, denoise, "
    "threshold) because shadows on the photographed page turned whole areas black. It can be switched off "
    "with `ocr_flatten_illumination`.",
    "OCR on video runs on every Nth processed frame with a faster median denoiser, to keep the dashboard responsive.",
    "OpenCV's OpenCL path is disabled: with PyTorch loaded it deadlocked process exit on Windows.",
    "Ultralytics sets OpenCV to one thread on import; the pipeline restores OpenCV's default thread count.",
    "Webcam input (optional in the handbook) is not implemented.",
    "T07's pass criterion is 4 of 5 key phrases plus at least 200 confident words, as written in `docs/test_results.md`.",
]:
    bullet(text)

h("9.3 Ethical considerations and privacy", 2)
for text in [
    "The system detects face-like regions; it does not identify anyone and makes no identity, threat or intent claims.",
    "It is not suitable for law-enforcement decisions, access control, safety-critical monitoring or unattended deployment.",
    "All processing is local. Uploaded video copies are deleted after processing; annotated results are "
    "saved in `outputs/`, which is excluded from version control.",
    "Only media the team is authorised to process should be used, and identifiable footage should not be "
    "published without permission. Some screenshots show identifiable people.",
]:
    bullet(text)
todo("record the source, licence or permission for each sample file and screenshot input (sample_image.jpg, "
     "sample_text.jpg, sample_video.mp4, sample_video_2.mp4, the office photo, the book page and the concourse video)")

h("9.4 Handled failure cases", 2)
for text in [
    "Unreadable image upload: friendly message, no crash (tested with corrupt bytes).",
    "Corrupt video upload: error message suggesting H.264 MP4; the uploaded copy and its empty output folder are removed.",
    "Start time past the end of the video: warning that no frames were processed.",
    "Missing Tesseract or YOLO weights: the failing module reports `[module] Error: message` with the fix; other modules continue.",
    "No CUDA: inference runs on CPU.",
]:
    bullet(text)

# --- 10. Conclusion ---------------------------------------------------------------------

h("10. Conclusion and future enhancements")
para("The prototype meets the handbook's definition of done for all nine capability areas: each module "
     "runs on supplied samples, produces visible output and is reachable from one dashboard through one "
     f"pipeline. The automated acceptance run passed {n_pass}/{len(TESTS)} tests, and results are saved as "
     "annotated media plus JSON and CSV.")
para("Definition-of-done evidence items (from `docs/test_results.md`):")
table(["Item", "Status", "Detail"], [list(r) for r in dod_rows()], [7, 2, 7.5])
para("Future enhancements (handbook P2):")
for text in [
    "GPU inference and a larger YOLO model for better accuracy at the same speed.",
    "Webcam and RTSP stream input.",
    "Accuracy evaluation against a labelled dataset.",
    "Motion compensation for moving cameras before background subtraction.",
    "A text detector (for example EAST) before Tesseract, for scene text.",
    "Persistent storage, alerting and multi-camera support.",
]:
    bullet(text)
todo("add the team's own reflection and lessons learned")
todo("link the demo recording")

# --- 11. References ---------------------------------------------------------------------

h("11. References")
REF = [0]
for text in [
    "OpenCV documentation: https://docs.opencv.org/",
    "Ultralytics documentation (YOLOv8, tracking): https://docs.ultralytics.com/",
    "ByteTrack: Zhang et al., \"ByteTrack: Multi-Object Tracking by Associating Every Detection Box\", ECCV 2022.",
    "Tesseract OCR documentation: https://tesseract-ocr.github.io/",
    "pytesseract: https://github.com/madmaze/pytesseract",
    "Streamlit documentation: https://docs.streamlit.io/",
    "scikit-image HOG: https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog",
    "Dalal and Triggs, \"Histograms of Oriented Gradients for Human Detection\", CVPR 2005.",
    "Viola and Jones, \"Rapid Object Detection using a Boosted Cascade of Simple Features\", CVPR 2001.",
    "Zivkovic, \"Improved Adaptive Gaussian Mixture Model for Background Subtraction\", ICPR 2004 (MOG2).",
    "Farnebäck, \"Two-Frame Motion Estimation Based on Polynomial Expansion\", SCIA 2003.",
    "COCO dataset (YOLO training classes): https://cocodataset.org/",
]:
    REF[0] += 1
    para(f"[{REF[0]}] {text}")
todo("add the sources of the sample media (dataset/media references)")

# --- save ---------------------------------------------------------------------------------

REPORT.parent.mkdir(parents=True, exist_ok=True)
doc.save(REPORT)
print(f"saved {REPORT.relative_to(ROOT).as_posix()} ({REPORT.stat().st_size / 1e6:.1f} MB), "
      f"{FIG[0]} figures, {len(TODOS)} TODOs:")
for t_ in TODOS:
    print("  -", t_)
