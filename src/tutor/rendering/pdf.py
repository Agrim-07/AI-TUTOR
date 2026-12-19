"""ReportLab implementation of DocumentRenderer (notes, Q&A; later PYQ and solutions PDFs).

All text is treated as untrusted: it is XML-escaped before it reaches ReportLab's paragraph markup,
so model or student text can never inject markup, links or images.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer

from tutor.domain.models import Provenance
from tutor.rendering.base import DocSection, DocumentRenderer

logger = logging.getLogger(__name__)

WINDOWS_FONTS = Path("C:/Windows/Fonts")
BASE_FONT, BOLD_FONT, ITALIC_FONT = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
ACCENT = colors.HexColor("#1d4e89")
MUTED = colors.HexColor("#5b6b7f")
_HEADING_STYLES = ("h1", "h2", "h3", "h4")


def _register_unicode_font() -> tuple[str, str, str]:
    """Use Arial (wider Unicode coverage) when available; otherwise ReportLab's built-in Helvetica."""
    try:
        pdfmetrics.registerFont(TTFont("TutorSans", str(WINDOWS_FONTS / "arial.ttf")))
        pdfmetrics.registerFont(TTFont("TutorSans-Bold", str(WINDOWS_FONTS / "arialbd.ttf")))
        pdfmetrics.registerFont(TTFont("TutorSans-Italic", str(WINDOWS_FONTS / "ariali.ttf")))
        pdfmetrics.registerFontFamily(
            "TutorSans",
            normal="TutorSans",
            bold="TutorSans-Bold",
            italic="TutorSans-Italic",
            boldItalic="TutorSans-Bold",
        )
    except Exception:
        return BASE_FONT, BOLD_FONT, ITALIC_FONT
    return "TutorSans", "TutorSans-Bold", "TutorSans-Italic"


def provenance_label(provenance: Provenance) -> str:
    """Human-readable provenance line shown under a section."""
    parts = [f"Source: {provenance.kind.value}"]
    if provenance.title:
        parts.append(provenance.title)
    if provenance.page:
        parts.append(f"p. {provenance.page}")
    return " | ".join(parts)


class ReportLabRenderer(DocumentRenderer):
    """A4 PDFs with headings, paragraphs, bullet lists and provenance labels."""

    def __init__(self) -> None:
        regular, bold, italic = _register_unicode_font()
        sheet = getSampleStyleSheet()
        self._body = ParagraphStyle("body", parent=sheet["BodyText"], fontName=regular, fontSize=10.5, leading=14.5)
        self._headings = [
            ParagraphStyle(
                name,
                parent=sheet["Heading1"],
                fontName=bold,
                fontSize=size,
                leading=size + 4,
                textColor=ACCENT,
                spaceBefore=space,
                spaceAfter=4,
            )
            for name, size, space in (("h1", 17, 10), ("h2", 14, 9), ("h3", 12, 7), ("h4", 11, 5))
        ]
        self._title = ParagraphStyle("title", parent=sheet["Title"], fontName=bold, fontSize=22, textColor=ACCENT)
        self._label = ParagraphStyle("label", parent=self._body, fontName=italic, fontSize=8.5, textColor=MUTED)
        self._disclaimer = ParagraphStyle(
            "disclaimer",
            parent=self._label,
            alignment=TA_CENTER,
            fontSize=9,
            leading=12,
            borderPadding=6,
            borderColor=MUTED,
            borderWidth=0.5,
        )

    def render(self, title: str, sections: list[DocSection], out_path: Path, *, disclaimer: str) -> Path:
        """Write the document and return its path."""
        out_path.write_bytes(self.render_bytes(title, sections, disclaimer=disclaimer))
        return out_path

    def render_bytes(self, title: str, sections: list[DocSection], *, disclaimer: str) -> bytes:
        """Build the PDF in memory (web download / Telegram document)."""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            title=title,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm,
            author="Winter Study Tutor (local)",
        )
        story: list = [Paragraph(escape(title), self._title), Spacer(1, 4 * mm)]
        story += [Paragraph(escape(disclaimer), self._disclaimer), Spacer(1, 6 * mm)]
        for section in sections:
            story += self._section(section, 0)
        doc.build(story, onLaterPages=self._footer(title), onFirstPage=self._footer(title))
        return buffer.getvalue()

    def _section(self, section: DocSection, depth: int) -> list:
        if section.heading == PAGE_BREAK:
            return [PageBreak()]
        style = self._headings[min(depth, len(self._headings) - 1)]
        flow: list = [Paragraph(escape(section.heading), style)] if section.heading else []
        if section.provenance:
            flow.append(Paragraph(escape(provenance_label(section.provenance)), self._label))
        flow += self._body_flowables(section.body)
        for child in section.children:
            flow += self._section(child, depth + 1)
        return flow

    def _body_flowables(self, body: str) -> list:
        """Paragraphs separated by blank lines; lines starting with '- ' become a bullet list."""
        flow: list = []
        bullets: list[str] = []

        def flush() -> None:
            if bullets:
                items = [ListItem(Paragraph(escape(b), self._body), leftIndent=10) for b in bullets]
                flow.append(
                    ListFlowable(
                        items, bulletType="bullet", start="•", leftIndent=12, bulletFontName=self._body.fontName
                    )
                )
                bullets.clear()

        for raw in body.splitlines():
            line = raw.strip()
            if line.startswith(("- ", "• ", "* ")):
                bullets.append(line[2:].strip())
                continue
            flush()
            if line:
                flow.append(Paragraph(_inline(line), self._body))
                flow.append(Spacer(1, 1.5 * mm))
        flush()
        return flow

    def _footer(self, title: str):
        def draw(canvas, doc) -> None:
            canvas.saveState()
            canvas.setFont(self._label.fontName, 8)
            canvas.setFillColor(MUTED)
            canvas.drawString(18 * mm, 9 * mm, title[:90])
            canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {doc.page}")
            canvas.restoreState()

        return draw


PAGE_BREAK = "\f"


def _inline(line: str) -> str:
    """Escape untrusted text, then turn **bold** markers (common in model output) into real bold."""
    text = escape(line)
    pieces = text.split("**")
    if len(pieces) % 2 == 0:  # unbalanced markers: show as plain text
        return text
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(pieces))
