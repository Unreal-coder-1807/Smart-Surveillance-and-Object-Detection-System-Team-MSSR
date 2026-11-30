"""OCR tests (handbook T07): Tesseract on assets/sample_text.jpg plus synthetic images
for coordinate scaling, inverted text and failure cases. Prints the extracted text and
saves the boxed image, the text and the binarised input to outputs/ocr/.

Run:  python -m pytest tests/test_ocr.py -v -s
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modules.ocr as ocr_module  # noqa: E402
from config import Config  # noqa: E402
from modules.ocr import OCRReader  # noqa: E402
from utils.drawing import draw_ocr_boxes  # noqa: E402

CFG = Config()
OUT = CFG.outputs_dir / "ocr"
BOX_KEYS = {"text", "confidence", "x1", "y1", "x2", "y2", "block", "line"}
# Phrases that appear on the sample page (checked after collapsing whitespace). The last two
# start in the shadowed left margin and were garbled before illumination flattening.
KEY_PHRASES = ["steepest descent", "gradient", "orthogonal", "quadratic", "conjugate gradients",
               "when given by the gradient", "since the gradient at this point"]


def synthetic(text: str = "HELLO WORLD", inverted: bool = False):
    """Small image with `text` at a known place. Returns (bgr, (x1, y1, x2, y2) of the text)."""
    img = np.full((90, 360, 3), 255, np.uint8)
    org, font, scale, thick = (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    if inverted:
        img = 255 - img
    return img, (org[0], org[1] - th, org[0] + tw, org[1] + base)


@pytest.fixture(scope="module")
def reader() -> OCRReader:
    return OCRReader(CFG)


@pytest.fixture(scope="module")
def sample():
    img = cv2.imread(str(CFG.sample_text_image))
    assert img is not None, f"missing {CFG.sample_text_image}"
    return img


@pytest.fixture(scope="module")
def sample_result(reader, sample):
    return reader.read(sample)


# --- engine -------------------------------------------------------------------

def test_engine_found(reader):
    assert Path(reader.cmd).is_file()
    print(f"\nTesseract {reader.version} at {reader.cmd}")


def test_missing_engine_is_actionable(monkeypatch):
    monkeypatch.setattr(ocr_module, "find_tesseract", lambda: None)
    with pytest.raises(RuntimeError, match=r"ocr: Tesseract executable not found.*winget install"):
        OCRReader(replace(CFG, tesseract_cmd=None))


def test_wrong_path_is_actionable():
    with pytest.raises(RuntimeError, match=r"ocr: configured tesseract_cmd does not exist.*TESSERACT_CMD"):
        OCRReader(replace(CFG, tesseract_cmd=r"C:\nowhere\tesseract.exe"))


def test_missing_language_is_actionable():
    with pytest.raises(RuntimeError, match=r"ocr: .*no 'xyz' language data"):
        OCRReader(replace(CFG, ocr_lang="xyz"))


# --- T07 sample page ------------------------------------------------------------

def test_sample_text(reader, sample, sample_result):
    before = sample.copy()
    res = reader.read(sample)
    assert np.array_equal(sample, before), "read() modified the input frame"

    text = res["text"]
    flat = " ".join(text.lower().split())
    found = [p for p in KEY_PHRASES if p in flat]
    assert len(found) >= 5, f"expected key phrases, found only {found}"
    assert "when given by the gradient" in flat, "shadowed line starts lost (illumination flattening?)"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) >= 10, "line breaks should be preserved"
    assert "\x0c" not in text and text == text.strip("\n")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_text.txt").write_text(text, encoding="utf-8")
    print(f"\n--- OCR text ({len(lines)} lines, {len(res['boxes'])} words >= {CFG.ocr_min_conf:.0f} conf, "
          f"mean conf {res['mean_confidence']}, scale {res['scale']}) ---\n{text}\n--- end ---")
    print(f"Key phrases found: {found}")


def test_sample_boxes(sample, sample_result):
    h, w = sample.shape[:2]
    boxes = sample_result["boxes"]
    assert len(boxes) >= 100
    for b in boxes:
        assert set(b) == BOX_KEYS
        assert type(b["text"]) is str and b["text"]
        assert type(b["confidence"]) is float and b["confidence"] >= CFG.ocr_min_conf
        assert all(type(b[k]) is int for k in ("x1", "y1", "x2", "y2", "block", "line"))
        assert 0 <= b["x1"] < b["x2"] <= w and 0 <= b["y1"] < b["y2"] <= h
    json.dumps(boxes)

    OUT.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(OUT / "sample_text_boxes.jpg"), draw_ocr_boxes(sample, boxes))
    assert cv2.imwrite(str(OUT / "sample_text_binary.png"), sample_result["processed"])
    (OUT / "sample_text_boxes.json").write_text(json.dumps(boxes, indent=1))


# --- coordinates, polarity, inputs ------------------------------------------------

def test_boxes_scaled_back_to_input_coordinates(reader):
    img, (tx1, ty1, tx2, ty2) = synthetic()
    res = reader.read(img)
    assert res["scale"] == pytest.approx(CFG.ocr_upscale), "small image should be upscaled"
    words = {b["text"].upper(): b for b in res["boxes"]}
    assert "HELLO" in words and "WORLD" in words, res["text"]
    for b in words.values():  # every box must sit on the drawn text, in ORIGINAL pixels
        assert tx1 - 6 <= b["x1"] < b["x2"] <= tx2 + 6, (b, (tx1, tx2))
        assert ty1 - 6 <= b["y1"] < b["y2"] <= ty2 + 6, (b, (ty1, ty2))
    assert words["HELLO"]["x2"] < words["WORLD"]["x1"]
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "synthetic_boxes.png"), draw_ocr_boxes(img, res["boxes"], show_text=True))


def test_light_text_on_dark_background(reader):
    img, _ = synthetic("CAMERA 7", inverted=True)
    res = reader.read(img)
    assert "CAMERA" in res["text"].upper()
    assert np.count_nonzero(res["processed"]) > res["processed"].size / 2, "binary should be dark-on-white"


def test_grayscale_input(reader):
    img, _ = synthetic()
    assert "HELLO" in reader.read(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))["text"].upper()


def test_blank_image(reader):
    res = reader.read(np.full((200, 300, 3), 255, np.uint8))
    assert res["text"] == "" and res["boxes"] == [] and res["mean_confidence"] is None


def test_bad_input(reader):
    with pytest.raises(ValueError, match="ocr"):
        reader.read(None)
    with pytest.raises(ValueError, match="ocr"):
        reader.read(np.zeros((0, 0, 3), np.uint8))


def test_unknown_denoise_method():
    with pytest.raises(ValueError, match="ocr: unknown ocr_denoise"):
        OCRReader(replace(CFG, ocr_denoise="magic")).read(synthetic()[0])


def test_clean_text_preserves_lines():
    raw = "line one  \nline two\n\n\n\nline three\n\x0c"
    assert OCRReader._clean_text(raw) == "line one\nline two\n\nline three"
