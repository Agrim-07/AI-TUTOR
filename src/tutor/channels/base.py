"""Channel adapters are thin: they translate transport events to TutorService calls.

Adding WhatsApp or Discord in Phase 2 = one new ChannelAdapter subclass (OCP).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from tutor.core.export_service import ExportedFile, ExportKind


@dataclass(frozen=True)
class InboundMessage:
    """A channel-neutral user event."""

    user_id: str
    text: str
    attachments: tuple[str, ...] = ()  # local file paths, already size-checked
    action: str | None = None  # e.g. "break", "wind_up", "flag_wrong"


@dataclass
class OutboundReply:
    """A channel-neutral reply; adapters decide how to render each part."""

    text: str
    buttons: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)


class TutorPort(Protocol):
    """What a channel needs from the core (ISP: nothing else is exposed)."""

    def handle(self, message: InboundMessage) -> AsyncIterator[str | OutboundReply]:
        """Stream text deltas, then zero or more structured replies."""
        ...

    def upload(self, user_id: str, filename: str, data: bytes) -> AsyncIterator[str | OutboundReply]:
        """Ingest an uploaded document for the active subject."""
        ...

    def subject_view(self, user_id: str) -> dict[str, Any]:
        """Knowledge map, plan and subjects of the active subject."""
        ...

    def export(self, user_id: str, kind: ExportKind) -> ExportedFile | None:
        """Notes or Q&A PDF of the active subject."""
        ...


class ChannelAdapter(ABC):
    """A transport (web, Telegram, ...) bound to the tutor core."""

    def __init__(self, tutor: TutorPort) -> None:
        self._tutor = tutor

    @abstractmethod
    async def start(self) -> None:
        """Begin receiving events."""

    @abstractmethod
    async def stop(self) -> None:
        """Release transport resources."""
