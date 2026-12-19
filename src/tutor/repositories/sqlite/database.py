"""SQLite database handle: connections with foreign keys on, and migrations applied at open."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from tutor.repositories.sqlite.migrations import migrate

BUSY_TIMEOUT_SECONDS = 30  # wait for the other process's write instead of failing with "database is locked"


class SQLiteDatabase:
    """Owns the database file and schema; repositories share one instance (SRP)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            # WAL: the web app and the Telegram bot are separate processes sharing this file.
            conn.execute("PRAGMA journal_mode=WAL")
            migrate(conn)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a short-lived connection (FKs enforced) that commits on success and rolls back on error."""
        conn = sqlite3.connect(self._path, timeout=BUSY_TIMEOUT_SECONDS)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
