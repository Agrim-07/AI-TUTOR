"""SQLite implementations of the repository interfaces (default, zero-setup backend).

Every query is parameterised and filtered by user_id (per-user data isolation).
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from tutor.domain.models import MasteryRecord, StudentType, UserProfile
from tutor.repositories.base import (
    CacheRepository,
    MasteryRepository,
    ProfileRepository,
    SessionStateRepository,
    TraceRepository,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS session_state (user_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS mastery (
    user_id TEXT NOT NULL, topic_id TEXT NOT NULL, score REAL NOT NULL,
    attempts INTEGER NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (user_id, topic_id));
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, agent TEXT NOT NULL,
    step TEXT NOT NULL, payload TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS cache (
    namespace TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, expires_at REAL NOT NULL,
    PRIMARY KEY (namespace, key));
"""


class SQLiteDatabase:
    """Owns the database file and schema; repositories share one instance (SRP)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a short-lived connection that commits on success."""
        conn = sqlite3.connect(self._path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


class SQLiteProfileRepository(ProfileRepository):
    """Profiles stored as JSON blobs keyed by user id."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def get(self, user_id: str) -> UserProfile | None:
        """Return the profile or None if the user is new."""
        with self._db.connect() as conn:
            row = conn.execute("SELECT data FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        if data.get("student_type"):
            data["student_type"] = StudentType(data["student_type"])
        return UserProfile(**data)

    def save(self, profile: UserProfile) -> None:
        """Insert or replace a profile."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO profiles (user_id, data) VALUES (?, ?)",
                (profile.user_id, json.dumps(asdict(profile))),
            )

    def delete_user(self, user_id: str) -> None:
        """Remove every record for the user across all tables."""
        with self._db.connect() as conn:
            for table in ("profiles", "session_state", "mastery", "traces"):
                conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))


class SQLiteSessionStateRepository(SessionStateRepository):
    """Opaque JSON state per user."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def load(self, user_id: str) -> dict[str, Any]:
        """Return saved state, or an empty dict."""
        with self._db.connect() as conn:
            row = conn.execute("SELECT data FROM session_state WHERE user_id = ?", (user_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def store(self, user_id: str, state: dict[str, Any]) -> None:
        """Persist state."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO session_state (user_id, data) VALUES (?, ?)",
                (user_id, json.dumps(state)),
            )


class SQLiteMasteryRepository(MasteryRepository):
    """Per-subtopic mastery rows."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def upsert(self, record: MasteryRecord) -> None:
        """Insert or update a mastery record."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO mastery (user_id, topic_id, score, attempts, updated_at) VALUES (?,?,?,?,?)",
                (record.user_id, record.topic_id, record.score, record.attempts, record.updated_at.isoformat()),
            )

    def for_user(self, user_id: str) -> list[MasteryRecord]:
        """All mastery records of one user."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT topic_id, score, attempts, updated_at FROM mastery WHERE user_id = ?", (user_id,)
            ).fetchall()
        return [MasteryRecord(user_id, t, s, a, datetime.fromisoformat(u)) for t, s, a, u in rows]


class SQLiteTraceRepository(TraceRepository):
    """Append-only agent step log."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def append(self, user_id: str, agent: str, step: str, payload: dict[str, Any]) -> None:
        """Record one agent step."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO traces (user_id, agent, step, payload, created_at) VALUES (?,?,?,?,?)",
                (user_id, agent, step, json.dumps(payload, default=str), time.time()),
            )

    def for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Return a user's traces, oldest first (used by tests and the trace viewer)."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT agent, step, payload FROM traces WHERE user_id = ? ORDER BY id", (user_id,)
            ).fetchall()
        return [{"agent": a, "step": s, "payload": json.loads(p)} for a, s, p in rows]


class SQLiteCacheRepository(CacheRepository):
    """Namespaced key/value cache with expiry."""

    def __init__(self, db: SQLiteDatabase, clock: Any = time.time) -> None:
        self._db = db
        self._clock = clock

    def get(self, namespace: str, key: str) -> dict[str, Any] | None:
        """Return a non-expired value or None."""
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT value, expires_at FROM cache WHERE namespace = ? AND key = ?", (namespace, key)
            ).fetchone()
        if row is None or row[1] < self._clock():
            return None
        return json.loads(row[0])

    def put(self, namespace: str, key: str, value: dict[str, Any], ttl_seconds: int) -> None:
        """Store a value with a time-to-live."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (namespace, key, value, expires_at) VALUES (?,?,?,?)",
                (namespace, key, json.dumps(value), self._clock() + ttl_seconds),
            )
