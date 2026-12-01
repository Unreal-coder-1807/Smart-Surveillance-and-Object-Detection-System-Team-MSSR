# CLAUDE.md

AI Smart Surveillance and Object Detection: a Python academic prototype. The spec is
`docs/AI_Smart_Surveillance_Project_Source_of_Truth.docx` (local only: git-ignored, not in the repository). Follow it, and record any
deviation in the report's limitations section.

## Rules

- **One entry point:** `streamlit run app.py`. Every module is called through `pipeline.py`. Do not add other launchers or notebooks as the app.
- **BGR internally.** Frames stay in OpenCV BGR order. Convert to RGB only at display time (`st.image`).
- **Never modify input frames.** Draw overlays on a copy (`frame.copy()`).
- **Coordinates refer to the resized, displayed frame.** Run detection on the resized frame, or scale boxes back to it before drawing or recording them.
- **Load models once.** YOLO, the Haar cascade and the Tesseract path load once per session (`st.cache_resource`). Create one MOG2 and tracker state per video stream, never per frame.
- **No custom training.** Use the pretrained `yolov8n.pt` only (cached in `models/` by `python download_weights.py`; `YoloBase` calls `download_weights.ensure_weights` if the file is missing, e.g. on a cloud deploy).
- **No identity recognition claims.** Haar finds face-like regions; YOLO labels are model predictions. Never claim recognition, threat or intent detection.
- **Errors name the failing module.** Wrap each module call at the pipeline boundary and raise or show `[module_name] ErrorType: message`, as `pipeline.ModuleError` does. Never swallow exceptions silently.

## Per-frame record (plain Python values only: no numpy types or arrays)

```python
{
  "frame_index": int,             # 0 for a still image
  "timestamp_sec": float | None,
  "detections": [{"class_name": str, "confidence": float,
                  "x1": int, "y1": int, "x2": int, "y2": int,
                  "track_id": int | None}],
  "faces": [{"x1": int, "y1": int, "x2": int, "y2": int}],
  "motion_regions": [{"x1": int, "y1": int, "x2": int, "y2": int, "area": int}],
  "ocr_text": str,
  "metrics": dict,                # processing_ms, fps, counts, ...
  "artifacts": dict,              # name -> file path (str)
}
```

Use `pipeline.empty_frame_record()` as the starting point.

## Layout

- `config.py`: the `Config` dataclass. All thresholds, paths and toggles live here.
- `modules/`: one file per CV capability, independent of Streamlit.
- `utils/drawing.py`: overlays. `utils/io_utils.py`: loading, saving and serialization.
- `outputs/`: generated files (git-ignored). `screenshots/`: evidence for submission.

## Commands

- Setup: `python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt`, then `python download_weights.py`
- Run: `streamlit run app.py`
- Check the environment: `python tests/test_environment.py`
- Never install `opencv-python-headless` next to `opencv-python`.
- Keep `opencv-python<5`. OpenCV 5 removed `cv2.CascadeClassifier`, which Haar face detection needs.
- Keep OpenCV's OpenCL off (`Config.opencv_use_opencl = False`). With torch loaded, Haar's OpenCL path deadlocks process exit on Windows. The flag is per-thread and Streamlit reruns in new threads, so `FaceDetector.detect` sets it on every call. `tests/test_app.py` fails if the app stops exiting.
- Importing Ultralytics makes OpenCV single-threaded (`cv2.setNumThreads(0)`). `YoloBase.__init__` restores it (`Config.opencv_threads`); without that Haar, HOG and OCR run 2-4x slower.
