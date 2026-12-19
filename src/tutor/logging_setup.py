"""Structured (JSON-lines) logging. Never pass secrets or user uploads into log records."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime

# Secrets that libraries put in log lines: Telegram puts the bot token in every Bot API URL
# (https://api.telegram.org/bot<TOKEN>/getUpdates), which httpx logs at INFO; also bearer keys.
_SECRET_PATTERNS = (
    (re.compile(r"bot\d{5,}:[A-Za-z0-9_-]{20,}"), "bot<redacted>"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1<redacted>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"), "sk-<redacted>"),
)


def redact(text: str) -> str:
    """Remove known secret shapes from a log message."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the JSON line for a record."""
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact(record.getMessage()),
        }
        if record.exc_info:
            entry["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger (idempotent)."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
