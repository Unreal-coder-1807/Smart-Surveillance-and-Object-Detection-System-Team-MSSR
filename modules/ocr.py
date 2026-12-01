"""OCR: Tesseract via pytesseract with grayscale/upscale/denoise/Otsu preprocessing.

Handbook section 4.8. Requires the native Tesseract engine; path comes from Config.tesseract_cmd
(auto-detected by config.find_tesseract) and is verified when OCRReader is created.
Output text may be incomplete or wrong; word confidences are kept so callers can show uncertainty.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pytesseract

from config import Config, find_tesseract

INSTALL_HELP = (
    "Install the Tesseract engine (pip's pytesseract is only the wrapper): "
    "Windows: winget install --id UB-Mannheim.TesseractOCR -e ; "
    "macOS: brew install tesseract ; Ubuntu/Debian: sudo apt install tesseract-ocr. "
    "Or set the TESSERACT_CMD environment variable / Config.tesseract_cmd to tesseract.exe."
)


class OCRReader:
    """Tesseract OCR. Create once per session; the engine path and language are checked in __init__."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        cmd = cfg.tesseract_cmd or find_tesseract()
        if not cmd:
            raise RuntimeError(f"ocr: Tesseract executable not found. {INSTALL_HELP}")
        if not Path(cmd).is_file():
            raise RuntimeError(f"ocr: configured tesseract_cmd does not exist: {cmd}. {INSTALL_HELP}")
        pytesseract.pytesseract.tesseract_cmd = cmd
        try:
            self.version = str(pytesseract.get_tesseract_version())
            langs = pytesseract.get_languages(config="")
        except Exception as e:  # noqa: BLE001 - re-raised with module name and fix
            raise RuntimeError(f"ocr: could not run Tesseract at {cmd}: {e}. {INSTALL_HELP}") from e
        if cfg.ocr_lang not in langs:
            raise RuntimeError(
                f"ocr: Tesseract at {cmd} has no '{cfg.ocr_lang}' language data (found: {langs or 'none'}). "
                "Reinstall Tesseract with that language, or point tesseract_cmd at a complete install."
            )
        self.cmd = cmd
        self._tess_config = f"--psm {int(cfg.ocr_psm)}"

    # --- preprocessing --------------------------------------------------------

    def _scale_for(self, h: int, w: int) -> float:
        long_side = max(h, w)
        return max(1.0, min(float(self.cfg.ocr_upscale), self.cfg.ocr_max_side / long_side))

    def _denoise(self, gray: np.ndarray, method: Optional[str] = None) -> np.ndarray:
        method = method or self.cfg.ocr_denoise
        if method == "nlmeans":
            return cv2.fastNlMeansDenoising(gray, None, self.cfg.ocr_nlmeans_h, 7, 21)
        if method == "median":
            return cv2.medianBlur(gray, 3)
        if method == "none":
            return gray
        raise ValueError(f"ocr: unknown ocr_denoise {method!r} (use nlmeans, median or none)")

    def _flatten(self, gray: np.ndarray) -> np.ndarray:
        """Even out lighting: divide by a background estimate (closing removes dark text strokes).

        Without this, global Otsu turns shadowed parts of a photographed page solid black.
        Light-on-dark images are handled by inverting before and after.
        """
        inverted = np.mean(gray) < 127
        if inverted:
            gray = cv2.bitwise_not(gray)
        k = max(15, int(max(gray.shape) * self.cfg.ocr_flatten_kernel_frac) | 1)
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        flat = cv2.divide(gray, background, scale=255)
        return cv2.bitwise_not(flat) if inverted else flat

    def preprocess(self, frame: np.ndarray, denoise: Optional[str] = None) -> tuple[np.ndarray, float]:
        """Return (binary image for Tesseract, scale applied). Dark text on white; input unchanged.

        `denoise` overrides cfg.ocr_denoise for this call (e.g. "median" for video frames).
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim not in (2, 3):
            raise ValueError(f"ocr: expected a BGR or grayscale image, got {getattr(frame, 'shape', type(frame))}")
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self._denoise(gray, denoise)  # before upscaling: same effect, fewer pixels
        scale = self._scale_for(*gray.shape)
        if scale > 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if self.cfg.ocr_flatten_illumination:
            gray = self._flatten(gray)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.count_nonzero(binary) < binary.size / 2:  # mostly dark: light text on dark background
            binary = cv2.bitwise_not(binary)
        return binary, scale

    # --- recognition ------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        """Keep line breaks; drop the form feed, trailing spaces and runs of blank lines."""
        lines = [ln.rstrip() for ln in text.replace("\x0c", "").splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")

    def _boxes(self, binary: np.ndarray, scale: float, width: int, height: int) -> tuple[list[dict[str, Any]], int]:
        """Return (confident word boxes in input coordinates, number of words Tesseract found)."""
        data = pytesseract.image_to_data(
            binary, lang=self.cfg.ocr_lang, config=self._tess_config, output_type=pytesseract.Output.DICT
        )
        boxes, found = [], 0
        for i, word in enumerate(data["text"]):
            word = (word or "").strip()
            if not word:  # layout rows (conf -1) have no text
                continue
            found += 1
            conf = float(data["conf"][i])
            # Pure punctuation ("|", "=", "\") is what Tesseract reads in edges and texture.
            if conf < self.cfg.ocr_min_conf or not any(ch.isalnum() for ch in word):
                continue
            x, y, w, h = (data[k][i] / scale for k in ("left", "top", "width", "height"))
            x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
            x2, y2 = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append({
                "text": word, "confidence": round(conf, 1),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "block": int(data["block_num"][i]), "line": int(data["line_num"][i]),
            })
        return boxes, found

    def read(self, frame: np.ndarray, denoise: Optional[str] = None) -> dict[str, Any]:
        """OCR one BGR (or grayscale) frame. The frame is not modified.

        `denoise` overrides cfg.ocr_denoise for this call ("nlmeans", "median" or "none").

        Returns {text, boxes, mean_confidence, word_ratio, accepted, raw_text, scale, processed}:
        - text: image_to_string output with line breaks preserved; "" if nothing was found or
          the result was rejected as noise (see accepted)
        - boxes: words with confidence >= cfg.ocr_min_conf containing a letter or digit, as
          {text, confidence, x1, y1, x2, y2, block, line} in INPUT-frame pixel coordinates
        - word_ratio: confident words / all words Tesseract found (None if it found none)
        - accepted: word_ratio >= cfg.ocr_min_word_ratio. Scenes without text make Tesseract
          read edges and texture as low-confidence junk; then text and boxes are emptied and
          the unfiltered string is kept in raw_text.
        - mean_confidence: mean confidence of the kept words (None if no words)
        - scale: upscale factor used internally; processed: the binary image Tesseract saw
        """
        binary, scale = self.preprocess(frame, denoise)
        try:
            raw = pytesseract.image_to_string(binary, lang=self.cfg.ocr_lang, config=self._tess_config)
            h, w = frame.shape[:2]
            boxes, found = self._boxes(binary, scale, w, h)
        except pytesseract.TesseractError as e:
            raise RuntimeError(f"ocr: Tesseract failed: {e}") from e
        ratio = len(boxes) / found if found else None
        accepted = ratio is not None and ratio >= self.cfg.ocr_min_word_ratio
        text = self._clean_text(raw)
        if not accepted:
            boxes = []
        confs = [b["confidence"] for b in boxes]
        return {
            "text": text if accepted else "",
            "boxes": boxes,
            "mean_confidence": round(float(np.mean(confs)), 1) if confs else None,
            "word_ratio": None if ratio is None else round(ratio, 3),
            "accepted": accepted,
            "raw_text": text,
            "scale": round(scale, 4),
            "processed": binary,
        }
