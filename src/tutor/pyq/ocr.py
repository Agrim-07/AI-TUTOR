"""OCR for scanned question papers and photos (local only; nothing leaves the machine).

OcrEngine is the abstraction (DIP); RapidOcrEngine uses rapidocr-onnxruntime, which installs from pip on
Windows with Python 3.13 and bundles its ONNX models in the wheel, so no model download happens at runtime
and no Tesseract binary is needed. Boxes are re-assembled into reading-order lines so the splitter sees
'Q1. ...' at the start of a line, as it would in a text PDF.
"""

from __future__ import annotations

import io
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.5
LINE_TOLERANCE = 0.6  # boxes whose vertical centres differ by less than 0.6 x line height share a line


class OcrUnavailableError(RuntimeError):
    """The OCR library is not installed or failed to load."""


class OcrEngine(ABC):
    """Image bytes in, plain text (one line per text line) out."""

    @abstractmethod
    def read(self, image: bytes) -> str:
        """Return the recognised text of one image."""


class RapidOcrEngine(OcrEngine):
    """rapidocr-onnxruntime, loaded lazily on first use (startup stays fast when OCR is never needed)."""

    def __init__(self) -> None:
        self._engine: Any = None

    def read(self, image: bytes) -> str:
        """Recognise text and rebuild reading-order lines."""
        engine = self._load()
        import numpy as np
        from PIL import Image  # Pillow is already a ReportLab dependency

        picture = np.array(Image.open(io.BytesIO(image)).convert("RGB"))
        result, _ = engine(picture)
        return boxes_to_text(result or [])

    def _load(self) -> Any:
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:  # optional dependency
                raise OcrUnavailableError("OCR is not installed (pip install rapidocr_onnxruntime)") from exc
            self._engine = RapidOCR()
        return self._engine


def boxes_to_text(result: Sequence[Sequence[Any]]) -> str:
    """[[box, text, score], ...] -> lines in reading order (top to bottom, then left to right)."""
    items = []
    for box, text, score in result:
        if float(score) < MIN_CONFIDENCE or not str(text).strip():
            continue
        ys = [point[1] for point in box]
        xs = [point[0] for point in box]
        items.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), str(text).strip()))
    items.sort(key=lambda item: (item[0], item[2]))
    lines: list[list[tuple[float, float, float, str]]] = []
    for item in items:
        if lines and abs(item[0] - lines[-1][0][0]) < LINE_TOLERANCE * max(item[1], lines[-1][0][1], 1.0):
            lines[-1].append(item)
        else:
            lines.append([item])
    return "\n".join(" ".join(part[3] for part in sorted(line, key=lambda p: p[2])) for line in lines)
