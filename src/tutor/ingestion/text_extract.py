"""Extract plain text from uploads. Uploaded content is untrusted data, never instructions."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from tutor.pyq.ocr import OcrEngine, OcrUnavailableError

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {".txt", ".md"}
PDF_SUFFIX = ".pdf"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {PDF_SUFFIX} | IMAGE_SUFFIXES
MAX_PDF_PAGES = 200
MAX_OCR_PAGES = 20  # OCR takes a few seconds per page


class ExtractionError(ValueError):
    """Raised when a file cannot be read; the message is safe to show the user."""


@dataclass(frozen=True)
class Extracted:
    """Text per page, and whether OCR produced it (shown to the learner: OCR text needs a closer review)."""

    pages: list[str]
    used_ocr: bool = False


def extract_text(filename: str, data: bytes, ocr: OcrEngine | None = None) -> list[str]:
    """Return text per page (one element for plain text files)."""
    return extract(filename, data, ocr).pages


def extract(filename: str, data: bytes, ocr: OcrEngine | None = None) -> Extracted:
    """Text per page; images and scanned PDFs go through local OCR when an engine is given."""
    suffix = Path(filename).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return Extracted([data.decode("utf-8", errors="replace")])
    if suffix == PDF_SUFFIX:
        pages = _pdf_pages(data)
        if any(p.strip() for p in pages):
            return Extracted(pages)
        if ocr is None:
            raise ExtractionError("This PDF has no text layer (it looks scanned). Please upload a text PDF.")
        return Extracted(_ocr_pdf(data, ocr), used_ocr=True)
    if suffix in IMAGE_SUFFIXES:
        if ocr is None:
            raise ExtractionError("Images are read with OCR only for question papers. Please upload a PDF or text.")
        return Extracted([_ocr(ocr, data)], used_ocr=True)
    raise ExtractionError(f"Unsupported file type '{suffix}'. Use PDF, TXT, MD, PNG or JPG.")


def _ocr(ocr: OcrEngine, image: bytes) -> str:
    try:
        return ocr.read(image)
    except OcrUnavailableError as exc:
        raise ExtractionError("OCR is not available on this machine, so scans cannot be read yet.") from exc
    except (OSError, ValueError) as exc:
        raise ExtractionError("This image could not be read. Is it a PNG or JPG?") from exc


def _ocr_pdf(data: bytes, ocr: OcrEngine) -> list[str]:
    """OCR every embedded page image of a scanned PDF (a scan is one full-page image per page)."""
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages[:MAX_OCR_PAGES]:
        images = list(page.images)
        pages.append("\n".join(_ocr(ocr, image.data) for image in images))
    if not any(p.strip() for p in pages):
        raise ExtractionError("No readable text was found in this scan. Try a sharper, well-lit copy.")
    return pages


def _pdf_pages(data: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractionError("This PDF is password-protected. Please upload an unlocked copy.")
        return [page.extract_text() or "" for page in reader.pages[:MAX_PDF_PAGES]]
    except PdfReadError as exc:
        raise ExtractionError("This PDF could not be read. Is it damaged?") from exc
