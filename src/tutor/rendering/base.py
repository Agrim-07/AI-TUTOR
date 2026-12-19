"""Output renderers: diagrams (per channel) and PDF documents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from tutor.domain.models import Provenance


class DiagramRenderer(ABC):
    """Turns a diagram spec (Mermaid-like text) into something a channel can show."""

    @abstractmethod
    def render(self, spec: str, out_dir: Path) -> str:
        """Return inline markup (web) or a path to an image file (Telegram/PDF)."""


@dataclass
class DocSection:
    """A titled section of a generated document, with its provenance label."""

    heading: str
    body: str
    provenance: Provenance | None = None
    children: list[DocSection] = field(default_factory=list)


class DocumentRenderer(ABC):
    """Builds PDFs (notes, Q&A, PYQ, solutions) from sections."""

    @abstractmethod
    def render(self, title: str, sections: list[DocSection], out_path: Path, *, disclaimer: str) -> Path:
        """Write the document and return its path."""
