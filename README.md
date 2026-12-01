# AI Smart Surveillance and Object Detection

An academic prototype. It takes an image or video, enhances and segments it, extracts HOG
features, detects faces (Haar) and objects (YOLOv8n), finds motion (MOG2 and optical flow),
tracks objects (ByteTrack) and reads text (Tesseract OCR). Results appear in a Streamlit
dashboard.

This is not a production security product. It does not identify people.

## Requirements

- Python 3.10 (tested on 3.10.10)
- Windows 11, CPU only (tested). No GPU needed. macOS and Linux should work but are untested.
- The Tesseract OCR engine (a separate native install, see below)
- About 1.5 GB of disk space for the Python packages

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_weights.py        # caches models/yolov8n.pt (~6 MB)
```

On macOS or Linux, activate with `source .venv/bin/activate`.

`requirements.txt` is frozen from the tested environment: every package, including the
transitive ones, is pinned to the version the tests passed with. On Windows, PyPI's
`torch==2.14.1` is the CPU build that was tested (`2.14.1+cpu`). On Linux, install the
CPU build first with
`pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`.

Do not install `opencv-python-headless` next to `opencv-python`, and keep `opencv-python`
below 5: OpenCV 5 removed `cv2.CascadeClassifier`, which Haar face detection needs.

### Tesseract OCR engine (required for OCR)

`pip install pytesseract` installs only the Python wrapper. You also need the native engine
(tested with 5.4.0):

- **Windows:** run `winget install --id UB-Mannheim.TesseractOCR -e`, or download the
  installer from <https://github.com/UB-Mannheim/tesseract/wiki> and keep the default
  folder `C:\Program Files\Tesseract-OCR`.
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`

`config.py` finds the engine automatically: first the `TESSERACT_CMD` environment variable,
then `PATH`, then the default Windows install folders. Check it with `tesseract --version`.
If Tesseract is missing, the app still runs and the OCR module reports
`[ocr] ...` as its error.

### Model weights

Object detection and tracking use the Ultralytics pretrained `yolov8n.pt` (COCO, 80
classes). `python download_weights.py` downloads it once into `models/`, which is
git-ignored. If the file is missing when the app first loads YOLO (for example on Streamlit
Community Cloud, where `models/` is not in the repository), it is downloaded automatically
(~6 MB, needs internet access). There is no custom training. Face detection uses OpenCV's bundled
`haarcascade_frontalface_default.xml`, so it needs no download.

## Run

```powershell
streamlit run app.py
```

This is the only entry point. Streamlit prints the local URL (normally
<http://localhost:8501>).

1. Choose **Image** or **Video** in the sidebar and upload a file, or leave the upload empty
   to use the sample.
2. Adjust the YOLO confidence, class filter, module toggles and (for video) the frame
   stride, start time and frame limit, or keep the defaults.
3. Press **Start**. The annotated result, counts, labels with confidence, OCR text,
   processing time and FPS appear, with tabs for preprocessing, segmentation, HOG,
   motion / optical flow, OCR and the raw JSON record.
4. Download the annotated image or video and the JSON / CSV results. Each run is also
   saved in `outputs/app/<timestamp>_<name>/`.

## Sample media

| File | Content | Used for |
|---|---|---|
| `assets/sample_image.jpg` | Person at a laptop, 1300×957 | Default image: preprocessing, segmentation, HOG, Haar, YOLO |
| `assets/sample_text.jpg` | Photographed book page, 1224×1632 | OCR (test T07) |
| `assets/sample_video_2.mp4` | Fixed camera, people walking, 1280×720, 24 fps, 46 s | Default video: motion, flow, tracking |
| `assets/sample_video.mp4` | Handheld street walk, 640×360, 30 fps, 10 min | Moving-camera case (noisy motion mask) |

## Tests

```powershell
python tests/test_environment.py    # dependencies, Haar cascade, Tesseract, YOLO weights
python -m pytest -q                 # unit and integration tests, including the app
python tests/acceptance.py          # handbook tests T01-T08 -> docs/test_results.md
```

## Project layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (the only entry point) |
| `config.py` | `Config` dataclass: paths, thresholds, module toggles |
| `pipeline.py` | Runs the modules and builds per-frame result records |
| `modules/` | preprocessing, segmentation, features (HOG), face_detection, object_detection, motion, tracking, ocr |
| `utils/` | drawing overlays, file I/O and serialization |
| `assets/` | sample image, text image and videos |
| `outputs/` | annotated images/videos and JSON/CSV results (generated, git-ignored) |
| `screenshots/` | evidence screenshots |
| `docs/` | test results, project report and the scripts that build the report and figure 3 (the project handbook is kept locally, not in the repository) |
| `tests/` | environment check, unit/integration tests, acceptance run |

## Limitations

- **Faces:** Haar finds face-like regions only. It does not recognize who a person is, and it
  misses faces that are small, turned or partly hidden.
- **Objects:** YOLO labels are model predictions, not verified facts. Expect false positives
  and false negatives (for example, people seen from above labelled "bird").
- **Motion:** MOG2 assumes a fixed camera. Lighting changes, shadows and camera movement
  trigger it. The first ~5 processed frames of each video show no foreground while the
  background model learns. Optical flow measures apparent image motion, not intent.
- **OCR:** text can be incomplete or wrong on blurred, small, curved or angled text. Text is
  shown only when at least half of the words Tesseract reports reach confidence 50; this
  hides junk on scenes without text but can also hide weak real text.
- **Speed (CPU):** about 2–3 processed video frames per second at 960 px wide, and 1–2 s per
  OCR call. By default the app processes every 2nd frame, at most 300 frames per run, and
  runs OCR on every 15th processed frame.
- **Scope:** one run at a time; no webcam, alerts, database or multi-camera support.
- The prototype is not suitable for law enforcement, access control, safety-critical
  monitoring or unattended deployment.

## Privacy

Uploaded files are processed locally and copies of uploaded videos are deleted after
processing. Annotated results are saved under `outputs/`, which is git-ignored. Do not
commit or publish identifiable footage without permission.
