"""Build screenshots/03_classical.png from a real pipeline run (evidence figure).

    python docs/make_classical_figure.py [image]      # default: assets/sample_image.jpg

1. Runs Pipeline.process_image on the image and saves its outputs to
   outputs/evidence/classical/ (the pipeline's own PNGs plus the resized input and grayscale).
2. Combines the saved files into a labelled 3x2 grid with Pillow. Panels are only scaled, with
   their aspect ratio kept: full frames are halved with a box (area-average) filter and the 64x128
   HOG visualization is doubled with nearest neighbour. No other processing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import Config  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from utils import io_utils  # noqa: E402

OUT = ROOT / "outputs" / "evidence" / "classical"
FIGURE = ROOT / "screenshots" / "03_classical.png"
CELL_W, CELL_H = 480, 360  # half of the 960-px-wide processed frame, plus room for 4:3 inputs
LABEL_H, PAD = 34, 10


def run_pipeline(image_path: Path) -> tuple[list[tuple[str, Path]], dict]:
    cfg = Config(enable_ocr=False)  # OCR is not part of this figure
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"cannot read {image_path}")
    _, record, images = Pipeline(cfg).process_image(image, out_dir=OUT)
    if record["metrics"]["errors"]:
        raise SystemExit(f"pipeline errors: {record['metrics']['errors']}")
    # The pipeline saves enhanced/edges/mask/hog_visualization; save the two it does not, losslessly.
    io_utils.save_image(images["resized"], OUT / "input_resized.png")
    io_utils.save_image(images["gray"], OUT / "gray.png")
    m = record["metrics"]
    h, w = images["resized"].shape[:2]
    hog_src = "person ROI" if m["hog_source"] == "person_roi" else "full frame"
    panels = [
        (f"Input ({image_path.name}, resized to {w}x{h})", OUT / "input_resized.png"),
        ("Grayscale", OUT / "gray.png"),
        (f"CLAHE (clip {cfg.clahe_clip_limit}, tiles {cfg.clahe_tile_grid[0]}x{cfg.clahe_tile_grid[1]})", OUT / "enhanced.png"),
        (f"Canny edges ({cfg.canny_low}/{cfg.canny_high})", OUT / "edges.png"),
        (f"Threshold mask ({cfg.threshold_method})", OUT / "mask.png"),
        (f"HOG visualization ({hog_src}, 64x128, 2x)", OUT / "hog_visualization.png"),
    ]
    return panels, m


def scaled(img: Image.Image) -> Image.Image:
    """Fit inside the cell keeping the aspect ratio: shrink with BOX, enlarge by an integer factor."""
    w, h = img.size
    if w <= CELL_W // 2 and h <= CELL_H // 2:
        k = max(1, min(CELL_W // w, CELL_H // h))
        return img.resize((w * k, h * k), Image.NEAREST)
    s = min(CELL_W / w, CELL_H / h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BOX)


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def compose(panels: list[tuple[str, Path]]) -> tuple[Image.Image, list[tuple[int, int, Image.Image]]]:
    cols, rows = 3, 2
    sheet = Image.new("RGB", (cols * (CELL_W + PAD) + PAD, rows * (CELL_H + LABEL_H + PAD) + PAD), "white")
    draw, f = ImageDraw.Draw(sheet), font(16)
    placed = []
    for i, (label, path) in enumerate(panels):
        img = scaled(Image.open(path).convert("RGB"))  # gray PNGs: L -> RGB copies the value to 3 channels
        cx = PAD + (i % cols) * (CELL_W + PAD)
        cy = PAD + (i // cols) * (CELL_H + LABEL_H + PAD)
        x, y = cx + (CELL_W - img.width) // 2, cy + (CELL_H - img.height) // 2
        sheet.paste(img, (x, y))
        placed.append((x, y, img))
        tw = draw.textlength(label, font=f)
        draw.text((cx + (CELL_W - tw) / 2, cy + CELL_H + 8), label, fill="black", font=f)
    return sheet, placed


def main() -> None:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Config().sample_image
    panels, m = run_pipeline(image_path)
    sheet, placed = compose(panels)
    # Check: each panel in the sheet is exactly its scaled source file.
    for (x, y, img), (label, _) in zip(placed, panels):
        if sheet.crop((x, y, x + img.width, y + img.height)).tobytes() != img.tobytes():
            raise SystemExit(f"panel mismatch: {label}")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(FIGURE, optimize=True)
    print(f"saved {FIGURE.relative_to(ROOT).as_posix()} {sheet.size} ({FIGURE.stat().st_size / 1e3:.0f} kB) "
          f"from {image_path.name}; panels from {OUT.relative_to(ROOT).as_posix()}/")
    print(f"HOG source {m['hog_source']} roi {m.get('hog_roi')}, descriptor length {m['hog_descriptor_length']}")


if __name__ == "__main__":
    main()
