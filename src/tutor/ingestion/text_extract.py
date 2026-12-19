"""Extract plain text from uploads. Uploaded content is untrusted data, never instructions."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {".txt", ".md"}
PDF_SUFFIX = ".pdf"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {PDF_SUFFIX} | IMAGE_SUFFIXES
MAX_PDF_PAGES = 200


class ExtractionError(ValueError):
    """Raised when a file cannot be read; the message is safe to show the user."""


def extract_text(filename: str, data: bytes) -> list[str]:
    """Return text per page (one element for plain text files)."""
    suffix = Path(filename).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return [data.decode("utf-8", errors="replace")]
    if suffix == PDF_SUFFIX:
        return _pdf_pages(data)
    if suffix in IMAGE_SUFFIXES:
        raise ExtractionError(
            "Scanned images need OCR, which arrives with the PYQ mapper. Please upload a PDF or text file."
        )
    raise ExtractionError(f"Unsupported file type '{suffix}'. Use PDF, TXT or MD.")


def _pdf_pages(data: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractionError("This PDF is password-protected. Please upload an unlocked copy.")
        pages = [page.extract_text() or "" for page in reader.pages[:MAX_PDF_PAGES]]
    except PdfReadError as exc:
        raise ExtractionError("This PDF could not be read. Is it damaged?") from exc
    if not any(p.strip() for p in pages):
        raise ExtractionError("This PDF has no text layer (it looks scanned). OCR support arrives with the PYQ mapper.")
    return pages
