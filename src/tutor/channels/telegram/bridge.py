"""Telegram-independent half of the Telegram channel: turns tutor output into chat messages.

SRP: no python-telegram-bot imports here, so the translation is unit-tested without Telegram.
The adapter (bot.py) only moves these messages over the wire.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from tutor.channels.base import NO_QUESTION_SEEN, InboundMessage, OutboundReply, TutorPort
from tutor.core.export_service import ExportedFile, ExportKind

TELEGRAM_TEXT_LIMIT = 4096
TELEGRAM_DOWNLOAD_LIMIT = 20 * 1024 * 1024  # Bot API getFile limit
EXPORT_COMMANDS = {
    "notes": ExportKind.NOTES,
    "qa": ExportKind.QA,
    "pyq": ExportKind.PYQ,
    "solutions": ExportKind.SOLUTIONS,
}
HELP_TEXT = (
    "Chat normally to study. Send a PDF, text file or photo to upload a syllabus or question paper.\n"
    "/notes, /qa, /pyq, /solutions: download your PDFs for the active subject\n"
    "/help: what I can do\n"
    "/whoami: your Telegram user id (for the bot owner's allowlist)"
)


@dataclass
class ChatMessage:
    """One message to send: text with an optional reply keyboard."""

    text: str
    buttons: list[str] = field(default_factory=list)
    question_id: str | None = None  # set on the message that shows a check question


class ChatLog:
    """What was said in which order, per chat, to tell a reply from a message that merely arrived later.

    Telegram numbers the messages of a chat in order. While the tutor works on one message, the next ones
    queue up and are handled right after the new question is sent, although the learner wrote them before
    seeing it. Comparing message numbers shows that; clocks (Telegram's and ours) could not be trusted to.
    """

    def __init__(self, keep: int = 200) -> None:
        self._keep = keep
        self._questions: dict[int, list[tuple[int, str]]] = {}
        self._handled: dict[int, list[int]] = {}

    def question_shown(self, chat_id: int, message_id: int, question_id: str) -> None:
        """Remember that the bot's message ``message_id`` shows this question."""
        shown = self._questions.setdefault(chat_id, [])
        shown.append((message_id, question_id))
        del shown[: -self._keep]

    def replies_to(self, chat_id: int, message_id: int) -> str | None:
        """The newest question above this message; NO_QUESTION_SEEN if all came later; None if unknown."""
        shown = self._questions.get(chat_id)
        if not shown:
            return None  # nothing asked since this process started
        return next((qid for shown_id, qid in reversed(shown) if shown_id < message_id), NO_QUESTION_SEEN)

    def first_time(self, chat_id: int, message_id: int) -> bool:
        """False if this message was already handled (a replayed or duplicated update)."""
        handled = self._handled.setdefault(chat_id, [])
        if message_id in handled:
            return False
        handled.append(message_id)
        del handled[: -self._keep]
        return True


def user_id_for(telegram_user_id: int) -> str:
    """Telegram users get their own id namespace; they never collide with web device ids."""
    return f"tg_{telegram_user_id}"


def parse_allowlist(raw: str) -> frozenset[int]:
    """Parse TELEGRAM_ALLOWED_USER_IDS; ignores blanks, rejects non-numbers."""
    ids = [part.strip() for part in raw.split(",") if part.strip()]
    bad = [part for part in ids if not part.isdigit()]
    if bad:
        raise ValueError(f"TELEGRAM_ALLOWED_USER_IDS must be numeric ids, got {bad}")
    return frozenset(int(part) for part in ids)


def split_text(text: str, limit: int = TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Split long text at paragraph, line or word boundaries so each piece fits one message."""
    pieces: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = max(rest.rfind("\n\n", 0, limit), rest.rfind("\n", 0, limit), rest.rfind(" ", 0, limit))
        cut = cut if cut > limit // 2 else limit
        pieces.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        pieces.append(rest)
    return pieces


async def collect(parts_stream) -> list[ChatMessage]:
    """Gather streamed deltas into one message, then one message per structured reply."""
    messages: list[ChatMessage] = []
    buffer: list[str] = []

    def flush() -> None:
        if "".join(buffer).strip():
            messages.extend(ChatMessage(piece) for piece in split_text("".join(buffer)))
        buffer.clear()

    async for part in parts_stream:
        if isinstance(part, OutboundReply):
            flush()
            pieces = split_text(part.text) or [""]
            messages.extend(ChatMessage(piece) for piece in pieces[:-1])
            messages.append(ChatMessage(pieces[-1], list(part.buttons), part.question_id))
        else:
            buffer.append(part)
    flush()
    return [m for m in messages if m.text.strip() or m.buttons]


class TelegramBridge:
    """What the bot does with each kind of update, expressed in tutor terms."""

    def __init__(self, tutor: TutorPort, max_upload_bytes: int, allowed: frozenset[int] = frozenset()) -> None:
        self._tutor = tutor
        self._max_upload = min(max_upload_bytes, TELEGRAM_DOWNLOAD_LIMIT)
        self._allowed = allowed

    def is_allowed(self, telegram_user_id: int) -> bool:
        """Empty allowlist = open bot."""
        return not self._allowed or telegram_user_id in self._allowed

    def upload_too_large(self, size: int | None) -> bool:
        """True if Telegram reports a size above our (or Telegram's) limit."""
        return size is not None and size > self._max_upload

    @property
    def max_upload_mb(self) -> int:
        """The effective upload limit in MB, for messages to the user."""
        return self._max_upload // (1024 * 1024)

    async def on_text(
        self, telegram_user_id: int, text: str, *, reply_to: str | None = None, sent_at: datetime | None = None
    ) -> list[ChatMessage]:
        """A chat message (or /start with empty text) goes to the tutor with the question it replies to."""
        inbound = InboundMessage(user_id_for(telegram_user_id), text, reply_to=reply_to, received_at=sent_at)
        return await collect(self._tutor.handle(inbound))

    async def on_file(self, telegram_user_id: int, filename: str, data: bytes) -> list[ChatMessage]:
        """An uploaded document or photo goes through the same ingest path as the web upload."""
        return await collect(self._tutor.upload(user_id_for(telegram_user_id), filename, data))

    def export(self, telegram_user_id: int, command: str) -> ExportedFile | None:
        """Render a PDF for /notes, /qa, /pyq or /solutions."""
        return self._tutor.export(user_id_for(telegram_user_id), EXPORT_COMMANDS[command])
