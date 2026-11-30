"""Streamlit dashboard: the single entry point.

Launch with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import Config
from pipeline import Pipeline


@st.cache_resource
def get_pipeline() -> Pipeline:
    # Models load once per session, not once per frame.
    return Pipeline(Config())


def main() -> None:
    st.set_page_config(page_title="AI Smart Surveillance", layout="wide")
    st.title("AI Smart Surveillance and Object Detection")
    pipe = get_pipeline()
    cfg = pipe.cfg

    with st.sidebar:
        st.header("Status")
        st.write("Tesseract:", cfg.tesseract_cmd or "not found")
        st.write("YOLO weights:", "cached" if cfg.yolo_weights.is_file() else "missing")

    st.info("Skeleton app. Modules are wired in during later stages.")


if __name__ == "__main__":
    main()
