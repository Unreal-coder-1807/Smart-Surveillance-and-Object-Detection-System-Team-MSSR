"""One-time setup: download yolov8n.pt into models/ so the demo never downloads at runtime.

Run:  python download_weights.py
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from config import Config


def main() -> None:
    cfg = Config()
    cfg.ensure_dirs()
    target = cfg.yolo_weights
    if target.is_file():
        print(f"Weights already cached: {target}")
        return

    from ultralytics import YOLO

    # Ultralytics downloads a bare model name into the current directory.
    cwd = os.getcwd()
    os.chdir(cfg.models_dir)
    try:
        model = YOLO(target.name)
        downloaded = Path(getattr(model, "ckpt_path", None) or target.name).resolve()
    finally:
        os.chdir(cwd)
    if downloaded != target.resolve():
        shutil.move(str(downloaded), target)
    print(f"Cached {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
