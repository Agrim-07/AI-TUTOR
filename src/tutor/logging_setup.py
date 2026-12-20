"""Structured (JSON-lines) logging. Never pass secrets or user uploads into log records."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Secrets that libraries put in log lines: Telegram puts the bot token in every Bot API URL
# (https://api.telegram.org/bot<TOKEN>/getUpdates), which httpx logs at INFO; python-telegram-bot URL-encodes
# its colon (%3A) when downloading files, and quotes a rejected token in its error text; also bearer keys.
_SECRET_PATTERNS = (
    (re.compile(r"(?i)bot\d{5,}(?::|%3A)[A-Za-z0-9_-]{20,}"), "bot<redacted>"),
    (re.compile(r"(?i)\d{6,}(?::|%3A)[A-Za-z0-9_-]{30,}"), "<redacted>"),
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


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Install the JSON formatter on the root logger (idempotent); also write to ``log_file`` if given."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=2, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    for old in root.handlers:
        if isinstance(old, RotatingFileHandler):
            old.close()
    root.handlers = handlers
    root.setLevel(level.upper())
