"""Streamlit dashboard: the single entry point.

Launch with:  streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import streamlit as st

from config import Config
from pipeline import HOG_SOURCE_PERSON, ModuleError, Pipeline

HOG_SOURCE_LABELS = {HOG_SOURCE_PERSON: "Person ROI", "full_frame": "Full frame"}


@st.cache_resource
def get_pipeline() -> Pipeline:
    # One pipeline per session; load and warm up YOLO at startup so no frame pays that cost.
    pipe = Pipeline(Config())
    try:
        pipe.warmup()
    except ModuleError:
        pass  # reported per run in metrics["errors"]["object_detection"]
    return pipe


def rgb(img: np.ndarray) -> np.ndarray:
    """BGR (internal) -> RGB (display). Grayscale passes through."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_input(uploaded, cfg: Config) -> tuple[np.ndarray | None, str]:
    if uploaded is not None:
        data = np.frombuffer(uploaded.getvalue(), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR), uploaded.name
    return cv2.imread(str(cfg.sample_image)), cfg.sample_image.name


def show_hog(record: dict, images: dict) -> None:
    m = record["metrics"]
    st.subheader("HOG features")
    if "hog_source" not in m:
        st.info("HOG did not run (disabled or failed; see errors).")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("HOG source", HOG_SOURCE_LABELS.get(m["hog_source"], m["hog_source"]))
    c2.metric("Descriptor length", m["hog_descriptor_length"])
    conf = m["hog_roi_confidence"]
    c3.metric("ROI confidence", "n/a" if conf is None else f"{conf:.2f}")
    st.caption(
        f"Reason: {m['hog_source_reason']}. ROI (x1, y1, x2, y2) = {tuple(m['hog_roi'])}; "
        f"padding (top, bottom, left, right) = {tuple(m['hog_padding'])} px to keep the aspect ratio."
    )
    w1, w2 = st.columns(2)
    w1.image(images["hog_window"], caption="Padded HOG window", width=192)
    w2.image(images["hog_visualization"], caption="HOG visualization", width=192)


def main() -> None:
    st.set_page_config(page_title="AI Smart Surveillance", layout="wide")
    st.title("AI Smart Surveillance and Object Detection")
    pipe = get_pipeline()
    base = pipe.cfg

    with st.sidebar:
        st.header("Input")
        uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp"])
        st.caption("No upload: uses assets/" + base.sample_image.name)
        st.header("Modules")
        enable_seg = st.checkbox("Segmentation", base.enable_segmentation)
        enable_obj = st.checkbox("YOLO object detection", base.enable_objects)
        enable_faces = st.checkbox("Haar face detection", base.enable_faces)
        enable_hog = st.checkbox("HOG features", base.enable_hog)
        enable_ocr = st.checkbox("OCR (Tesseract)", base.enable_ocr)
        conf = st.slider("YOLO confidence", 0.05, 0.95, base.yolo_conf, 0.05)
        st.header("Status")
        st.write("Tesseract:", "found" if base.tesseract_cmd else "not found")
        st.write("YOLO weights:", "cached" if base.yolo_weights.is_file() else "missing")
        run = st.button("Process", type="primary")

    if not run:
        st.info("Choose an input and press **Process**.")
        return

    cfg = replace(base, enable_segmentation=enable_seg, enable_objects=enable_obj,
                  enable_faces=enable_faces, enable_hog=enable_hog, enable_ocr=enable_ocr,
                  yolo_conf=conf)
    image, name = load_input(uploaded, cfg)
    try:
        with st.spinner("Processing..."):
            annotated, record, images = pipe.process_image(image, cfg)
    except ModuleError as e:
        st.error(str(e))
        return

    m = record["metrics"]
    for msg in m["errors"].values():
        st.error(msg)

    left, right = st.columns([3, 2])
    with left:
        st.image(rgb(annotated), caption=f"{name}: objects (blue), faces (green), HOG ROI (red), OCR words", width="stretch")
        st.caption("Face boxes mark face-like regions only; no identity recognition is performed.")
    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Objects", m.get("object_count", 0))
        c2.metric("Faces", m.get("face_count", 0))
        c3.metric("Processing time", f"{m['processing_ms']:.0f} ms")
        if "yolo_device" in m:
            st.caption(f"YOLO device: {m['yolo_device']}" + (f" ({m['yolo_device_note']})" if m.get("yolo_device_note") else ""))
        if cfg.enable_faces and not record["faces"] and "face_detection" not in m["errors"]:
            st.info("No faces detected.")
        if record["detections"]:
            st.dataframe(
                [{k: d[k] for k in ("class_name", "confidence", "x1", "y1", "x2", "y2")} for d in record["detections"]],
                width="stretch",
            )
        elif cfg.enable_objects:
            st.info("No objects detected.")

    show_hog(record, images)

    if cfg.enable_ocr:
        st.subheader("OCR text")
        if "ocr" in m["errors"]:
            st.info("OCR did not run; see the error above.")
        elif record["ocr_text"]:
            st.caption(f"{m['ocr_word_count']} words at confidence >= {cfg.ocr_min_conf:.0f} "
                       f"(mean {m['ocr_mean_confidence']}). OCR output may be incomplete or wrong.")
            st.text(record["ocr_text"])
        else:
            st.info("No text found.")

    if cfg.enable_segmentation and "edges" in images:
        st.subheader("Preprocessing and segmentation")
        cols = st.columns(4)
        for col, key, cap in zip(cols, ("enhanced", "edges", "mask", "contours"),
                                 ("CLAHE enhanced", "Canny edges", "Threshold mask", "Contours")):
            col.image(rgb(images[key]), caption=cap, width="stretch")

    with st.expander("Frame record (JSON)"):
        st.json(record)


if __name__ == "__main__":
    main()
