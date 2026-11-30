# AI Smart Surveillance and Object Detection

An academic prototype. It takes an image or video, enhances and segments it, extracts HOG
features, detects faces (Haar) and objects (YOLOv8n), finds motion (MOG2 and optical flow),
tracks objects (ByteTrack) and reads text (Tesseract OCR). Results appear in a Streamlit
dashboard.

This is not a production security product. It does not identify people.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_weights.py        # caches models/yolov8n.pt (~6 MB)
```

On macOS or Linux, activate with `source .venv/bin/activate`.

### Tesseract OCR engine (required for OCR)

`pip install pytesseract` installs only the Python wrapper. You also need the native engine:

- **Windows:** run `winget install --id UB-Mannheim.TesseractOCR -e`, or download the
  installer from <https://github.com/UB-Mannheim/tesseract/wiki> and keep the default
  folder `C:\Program Files\Tesseract-OCR`.
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`

`config.py` finds the engine automatically: first `TESSERACT_CMD`, then `PATH`, then the
default Windows install folders. Check it with `tesseract --version`.

## Run

```powershell
streamlit run app.py
```

## Check the environment

```powershell
python tests/test_environment.py
```

This checks that every dependency and project module imports, that the Haar cascade loads,
that Tesseract is reachable and that the YOLO weights are cached.

## Project layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (the only entry point) |
| `config.py` | `Config` dataclass: paths, thresholds, module toggles |
| `pipeline.py` | Runs the modules and builds per-frame result records |
| `modules/` | preprocessing, segmentation, features (HOG), face_detection, object_detection, motion, tracking, ocr |
| `utils/` | drawing overlays, file I/O and serialization |
| `assets/` | sample image, text image and video |
| `outputs/` | annotated images/videos and JSON/CSV results (generated) |
| `screenshots/` | evidence screenshots |
| `docs/` | project handbook and report |

## Model and media

- Object detection uses the Ultralytics pretrained `yolov8n.pt` (COCO, 80 classes). There is
  no custom training.
- Face detection uses OpenCV's bundled `haarcascade_frontalface_default.xml`.

## Limitations

- Haar finds face-like regions only. It does not recognize who a person is.
- YOLO labels are model predictions. Expect false positives and false negatives.
- Lighting changes, shadows and camera movement can trigger motion detection.
- OCR can fail on blurred, small or angled text.
- The prototype is not suitable for law enforcement, access control or safety-critical use.
