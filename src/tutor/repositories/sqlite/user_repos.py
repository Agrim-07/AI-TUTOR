"""User-level SQLite repositories: profiles, interview state, settings, subjects, traces, cache."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from tutor.domain.models import StudentType, Subject, SubjectKind, SubjectRef, UserProfile, UserSettings
from tutor.repositories.base import (
    CacheRepository,
    ProfileRepository,
    SessionStateRepository,
    SubjectRepository,
    TraceRepository,
    UserSettingsRepository,
)
from tutor.repositories.sqlite.database import SQLiteDatabase

# Every table holding user data; delete_user clears all of them (subject tables also cascade).
USER_TABLES = (
    "pyq_solutions",
    "pyq_questions",
    "pyq_papers",
    "claims",
    "lessons",
    "attempts",
    "misconceptions",
    "reviews",
    "mastery",
    "concepts",
    "subject_state",
    "artifacts",
    "documents",
    "subjects",
    "user_settings",
    "session_state",
    "profiles",
    "traces",
)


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
            for table in USER_TABLES:
                conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))


class SQLiteSessionStateRepository(SessionStateRepository):
    """User-level JSON state."""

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
                "INSERT OR REPLACE INTO session_state (user_id, data) VALUES (?, ?)", (user_id, json.dumps(state))
            )


class SQLiteUserSettingsRepository(UserSettingsRepository):
    """Settings as a JSON blob (new optional fields need no migration)."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def get(self, user_id: str) -> UserSettings:
        """Return settings, with defaults for a new user."""
        with self._db.connect() as conn:
            row = conn.execute("SELECT data FROM user_settings WHERE user_id = ?", (user_id,)).fetchone()
        data = json.loads(row[0]) if row else {}
        if data.get("last_active_at"):
            data["last_active_at"] = datetime.fromisoformat(data["last_active_at"])
        data.pop("user_id", None)
        return UserSettings(user_id=user_id, **data)

    def save(self, settings: UserSettings) -> None:
        """Insert or replace settings."""
        data = asdict(settings)
        data["last_active_at"] = settings.last_active_at.isoformat() if settings.last_active_at else None
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO user_settings (user_id, data) VALUES (?, ?)",
                (settings.user_id, json.dumps(data)),
            )


class SQLiteSubjectRepository(SubjectRepository):
    """Registered subjects per user."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def ensure(self, subject: Subject) -> None:
        """Register the subject if new; an existing subject and its history are left untouched."""
        ref = subject.ref
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO subjects (user_id, subject_code, scope, kind, title, institution, course,"
                " syllabus_version, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    ref.user_id,
                    ref.subject_code,
                    ref.scope,
                    subject.kind.value,
                    subject.title,
                    subject.institution,
                    subject.course,
                    subject.syllabus_version,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def get(self, ref: SubjectRef) -> Subject | None:
        """Return one subject."""
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT subject_code, scope, kind, title, institution, course, syllabus_version FROM subjects"
                " WHERE user_id = ? AND subject_code = ? AND scope = ?",
                (ref.user_id, ref.subject_code, ref.scope),
            ).fetchone()
        return _subject(ref.user_id, row) if row else None

    def list_for_user(self, user_id: str) -> list[Subject]:
        """All subjects of one user, oldest first."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT subject_code, scope, kind, title, institution, course, syllabus_version FROM subjects"
                " WHERE user_id = ? ORDER BY created_at",
                (user_id,),
            ).fetchall()
        return [_subject(user_id, row) for row in rows]


def _subject(user_id: str, row: tuple) -> Subject:
    code, scope, kind, title, institution, course, version = row
    return Subject(SubjectRef(user_id, code, scope), SubjectKind(kind), title, institution, course, version)


class SQLiteTraceRepository(TraceRepository):
    """Append-only agent step log."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def append(
        self, user_id: str, agent: str, step: str, payload: dict[str, Any], subject_code: str | None = None
    ) -> None:
        """Record one agent step."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO traces (user_id, agent, step, payload, created_at, subject_code) VALUES (?,?,?,?,?,?)",
                (user_id, agent, step, json.dumps(payload, default=str), time.time(), subject_code),
            )

    def for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Return a user's traces, oldest first (used by tests and the trace viewer)."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT agent, step, payload, subject_code FROM traces WHERE user_id = ? ORDER BY id", (user_id,)
            ).fetchall()
        return [{"agent": a, "step": s, "payload": json.loads(p), "subject_code": c} for a, s, p, c in rows]


class SQLiteCacheRepository(CacheRepository):
    """Namespaced key/value cache with expiry."""

    def __init__(self, db: SQLiteDatabase, clock: Callable[[], float] = time.time) -> None:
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
