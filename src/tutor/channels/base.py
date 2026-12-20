"""Channel adapters are thin: they translate transport events to TutorService calls.

Adding WhatsApp or Discord in Phase 2 = one new ChannelAdapter subclass (OCP).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from tutor.core.export_service import ExportedFile, ExportKind

NO_QUESTION_SEEN = ""


@dataclass(frozen=True)
class InboundMessage:
    """A channel-neutral user event."""

    user_id: str
    text: str
    attachments: tuple[str, ...] = ()  # local file paths, already size-checked
    action: str | None = None  # e.g. "break", "wind_up", "flag_wrong"
    # Which check question the user had seen when writing this: its id, NO_QUESTION_SEEN, or None if the
    # channel cannot tell (then received_at decides). Only a reply to the pending question may be graded.
    reply_to: str | None = None
    received_at: datetime | None = None  # None: stamped when the core first sees the message


@dataclass
class OutboundReply:
    """A channel-neutral reply; adapters decide how to render each part."""

    text: str
    buttons: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    question_id: str | None = None  # set when this message shows a check question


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
