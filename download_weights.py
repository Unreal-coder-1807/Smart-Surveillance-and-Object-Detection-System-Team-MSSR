"""Download yolov8n.pt into models/ (git-ignored).

Run:  python download_weights.py

Running it once at setup avoids a download on first use. If the file is missing (for example
on a cloud deployment, where models/ is not in the repository), YOLO loading calls
ensure_weights() and downloads it then.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from config import Config

_LOCK = threading.Lock()  # detector and tracker may load in different Streamlit threads


def ensure_weights(cfg: Optional[Config] = None) -> Path:
    """Return cfg.yolo_weights, downloading the official Ultralytics release asset if missing."""
    cfg = cfg or Config()
    target = cfg.yolo_weights
    with _LOCK:
        if not target.is_file():
            from ultralytics.utils.downloads import attempt_download_asset

            target.parent.mkdir(parents=True, exist_ok=True)
            # Downloads to this exact path; unlike YOLO("yolov8n.pt") it does not use the
            # working directory, which is shared by every session of a Streamlit server.
            attempt_download_asset(str(target))
        if not target.is_file():
            raise FileNotFoundError(f"download did not produce {target}")
    return target


def main() -> None:
    cfg = Config()
    cfg.ensure_dirs()
    existed = cfg.yolo_weights.is_file()
    target = ensure_weights(cfg)
    print(f"{'Weights already cached' if existed else 'Cached'}: {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
