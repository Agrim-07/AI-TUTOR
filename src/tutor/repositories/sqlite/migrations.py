"""Versioned schema migrations. Each migration runs once, in order, inside one transaction.

v1: the Stage 2 schema (user-keyed only).
v2: P08 subject-isolated model. Every learning-data table is keyed by
    (user_id, subject_code, scope) and references the central `concepts` table through
    composite foreign keys, so a row can never point at another user's or subject's concept.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime

from tutor.domain.models import normalize_subject_code, slugify

LEGACY_SUBJECT = "UNASSIGNED"
LEGACY_UNIT = "Learner requests"

V1_SCHEMA = """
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

_SUBJECT_KEY = "user_id TEXT NOT NULL, subject_code TEXT NOT NULL, scope TEXT NOT NULL DEFAULT ''"
_FK_SUBJECT = "FOREIGN KEY (user_id, subject_code, scope) REFERENCES subjects ON DELETE CASCADE"
_FK_CONCEPT = (
    "FOREIGN KEY (user_id, subject_code, scope, concept_id) "
    "REFERENCES concepts (user_id, subject_code, scope, concept_id) ON DELETE CASCADE"
)

V2_SCHEMA = f"""
CREATE TABLE user_settings (user_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE subjects (
    {_SUBJECT_KEY}, kind TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', institution TEXT NOT NULL DEFAULT '',
    course TEXT NOT NULL DEFAULT '', syllabus_version TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
    CHECK (subject_code <> '' AND user_id <> ''), PRIMARY KEY (user_id, subject_code, scope));
CREATE TABLE concepts (
    {_SUBJECT_KEY}, concept_id TEXT NOT NULL, unit TEXT NOT NULL, topic TEXT NOT NULL,
    subtopic TEXT NOT NULL DEFAULT '', origin TEXT NOT NULL, weightage REAL NOT NULL DEFAULT 0,
    prerequisites TEXT NOT NULL DEFAULT '[]', depth TEXT NOT NULL DEFAULT '', est_minutes INTEGER NOT NULL DEFAULT 0,
    position INTEGER NOT NULL, PRIMARY KEY (user_id, subject_code, scope, concept_id), {_FK_SUBJECT});
CREATE TABLE mastery_v2 (
    {_SUBJECT_KEY}, concept_id TEXT NOT NULL, score REAL NOT NULL, attempts INTEGER NOT NULL,
    progress TEXT NOT NULL, layer TEXT NOT NULL, layer_reason TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, subject_code, scope, concept_id), {_FK_CONCEPT});
CREATE TABLE attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, concept_id TEXT NOT NULL, question TEXT NOT NULL,
    answer TEXT NOT NULL, verdict TEXT, reasoning_ok INTEGER, misconception TEXT, created_at TEXT NOT NULL,
    {_FK_CONCEPT});
CREATE TABLE misconceptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, concept_id TEXT NOT NULL,
    student_response TEXT NOT NULL, verdict TEXT NOT NULL, misconception TEXT NOT NULL, correction TEXT NOT NULL,
    created_at TEXT NOT NULL, resolved_at TEXT, retention_check_due TEXT, {_FK_CONCEPT});
CREATE TABLE reviews (
    {_SUBJECT_KEY}, concept_id TEXT NOT NULL, due_at TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{{}}',
    deferrals INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (user_id, subject_code, scope, concept_id), {_FK_CONCEPT});
CREATE TABLE subject_state (
    {_SUBJECT_KEY}, data TEXT NOT NULL, PRIMARY KEY (user_id, subject_code, scope), {_FK_SUBJECT});
CREATE TABLE artifacts (
    {_SUBJECT_KEY}, kind TEXT NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, subject_code, scope, kind), {_FK_SUBJECT});
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, kind TEXT NOT NULL, filename TEXT NOT NULL,
    path TEXT NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL, {_FK_SUBJECT});
CREATE INDEX idx_attempts_concept ON attempts (user_id, subject_code, scope, concept_id);
CREATE INDEX idx_misconceptions_subject ON misconceptions (user_id, subject_code, scope);
CREATE INDEX idx_reviews_due ON reviews (user_id, subject_code, scope, due_at);
ALTER TABLE traces ADD COLUMN subject_code TEXT;
"""


def _run_script(conn: sqlite3.Connection, script: str) -> None:
    """Execute statements one by one (executescript would commit and break atomicity)."""
    for statement in script.split(";"):
        if statement.strip():
            conn.execute(statement)


def _v1(conn: sqlite3.Connection) -> None:
    _run_script(conn, V1_SCHEMA)


def _v2(conn: sqlite3.Connection) -> None:
    _run_script(conn, V2_SCHEMA)
    profiles = {uid: json.loads(data) for uid, data in conn.execute("SELECT user_id, data FROM profiles")}
    _migrate_legacy_mastery(conn, profiles)
    _migrate_legacy_session_state(conn, profiles)
    conn.execute("DROP TABLE mastery")
    conn.execute("ALTER TABLE mastery_v2 RENAME TO mastery")


def _legacy_subject(conn: sqlite3.Connection, user_id: str, profile: dict) -> str:
    """Attach legacy rows to the subject in the user's profile (or UNASSIGNED) and register it."""
    raw = profile.get("target_subject_code") or profile.get("exam") or LEGACY_SUBJECT
    code = normalize_subject_code(raw)
    kind = "exam" if profile.get("student_type") == "exam" else "college"
    conn.execute(
        "INSERT OR IGNORE INTO subjects (user_id, subject_code, scope, kind, created_at) VALUES (?, ?, '', ?, ?)",
        (user_id, code, kind, _now()),
    )
    return code


def _migrate_legacy_mastery(conn: sqlite3.Connection, profiles: dict[str, dict]) -> None:
    rows = conn.execute("SELECT user_id, topic_id, score, attempts, updated_at FROM mastery").fetchall()
    for position, (user_id, topic, score, attempts, updated_at) in enumerate(rows):
        code = _legacy_subject(conn, user_id, profiles.get(user_id, {}))
        concept_id = f"adhoc/{slugify(topic)}"
        conn.execute(
            "INSERT OR IGNORE INTO concepts (user_id, subject_code, scope, concept_id, unit, topic, origin, position)"
            " VALUES (?, ?, '', ?, ?, ?, 'learner-request', ?)",
            (user_id, code, concept_id, LEGACY_UNIT, topic, position),
        )
        conn.execute(
            "INSERT OR REPLACE INTO mastery_v2 (user_id, subject_code, scope, concept_id, score, attempts, progress,"
            " layer, layer_reason, updated_at) VALUES (?, ?, '', ?, ?, ?, 'taught', 'not enough evidence',"
            " 'migrated from v1', ?)",
            (user_id, code, concept_id, score, attempts, updated_at),
        )


def _migrate_legacy_session_state(conn: sqlite3.Connection, profiles: dict[str, dict]) -> None:
    """Move v1 teaching state into the per-subject table; keep only interview state at user level."""
    for user_id, data in conn.execute("SELECT user_id, data FROM session_state").fetchall():
        state = json.loads(data)
        if state.get("phase") in (None, "profile"):
            continue
        code = _legacy_subject(conn, user_id, profiles.get(user_id, {}))
        subject_state = {"phase": "choose_topic"}  # a pending v1 question had no concept id; restart cleanly
        conn.execute(
            "INSERT OR REPLACE INTO subject_state (user_id, subject_code, scope, data) VALUES (?, ?, '', ?)",
            (user_id, code, json.dumps(subject_state)),
        )
        user_state = {"phase": "ready", "answered": state.get("answered", [])}
        conn.execute("UPDATE session_state SET data = ? WHERE user_id = ?", (json.dumps(user_state), user_id))
        conn.execute(
            "INSERT OR REPLACE INTO user_settings (user_id, data) VALUES (?, ?)",
            (user_id, json.dumps({"active_subject_code": code})),
        )


V3_SCHEMA = f"""
CREATE TABLE lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, concept_id TEXT NOT NULL, kind TEXT NOT NULL,
    content TEXT NOT NULL, model_id TEXT NOT NULL, created_at TEXT NOT NULL, {_FK_CONCEPT});
CREATE TABLE claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, concept_id TEXT NOT NULL, lesson_id INTEGER NOT NULL
    REFERENCES lessons (id) ON DELETE CASCADE, claim TEXT NOT NULL, source_model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'unverified', created_at TEXT NOT NULL, {_FK_CONCEPT});
CREATE INDEX idx_lessons_subject ON lessons (user_id, subject_code, scope);
CREATE INDEX idx_claims_subject ON claims (user_id, subject_code, scope, status);
ALTER TABLE attempts ADD COLUMN ideas TEXT NOT NULL DEFAULT '[]';
ALTER TABLE mastery ADD COLUMN layer_since INTEGER NOT NULL DEFAULT 0
"""


def _v3(conn: sqlite3.Connection) -> None:
    _run_script(conn, V3_SCHEMA)


V4_SCHEMA = f"""
CREATE TABLE pyq_papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, filename TEXT NOT NULL, source_code TEXT NOT NULL,
    exam TEXT NOT NULL, year INTEGER, used_ocr INTEGER NOT NULL, created_at TEXT NOT NULL, {_FK_SUBJECT});
CREATE TABLE pyq_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, {_SUBJECT_KEY}, paper_id INTEGER NOT NULL
    REFERENCES pyq_papers (id) ON DELETE CASCADE, number TEXT NOT NULL, text TEXT NOT NULL, marks INTEGER,
    status TEXT NOT NULL, match TEXT NOT NULL, concept_id TEXT, reason TEXT NOT NULL DEFAULT '', group_id INTEGER,
    {_FK_SUBJECT});
CREATE TABLE pyq_solutions (
    {_SUBJECT_KEY}, group_id INTEGER NOT NULL, marks INTEGER NOT NULL, content TEXT NOT NULL,
    model_id TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (user_id, subject_code, scope, group_id, marks),
    {_FK_SUBJECT});
CREATE INDEX idx_pyq_questions_subject ON pyq_questions (user_id, subject_code, scope, match)
"""


def _v4(conn: sqlite3.Connection) -> None:
    _run_script(conn, V4_SCHEMA)


V5_SCHEMA = """
ALTER TABLE claims ADD COLUMN checked_by TEXT NOT NULL DEFAULT '';
ALTER TABLE claims ADD COLUMN check_note TEXT NOT NULL DEFAULT ''
"""


def _v5(conn: sqlite3.Connection) -> None:
    """Stage 8: who checked a claim (model id) and the checker's note (e.g. a correction)."""
    _run_script(conn, V5_SCHEMA)


def _now() -> str:
    return datetime.now(UTC).isoformat()


MIGRATIONS: tuple[Callable[[sqlite3.Connection], None], ...] = (_v1, _v2, _v3, _v4, _v5)


def current_version(conn: sqlite3.Connection) -> int:
    """Return the applied schema version (0 for a new database)."""
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    row = conn.execute("SELECT version FROM schema_version").fetchone()
    if row is not None:
        return row[0]
    has_v1 = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='profiles'").fetchone()
    return 1 if has_v1 else 0  # Stage 2 databases predate the version table


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations in order and return the new version."""
    previous_mode = conn.isolation_level
    conn.isolation_level = None  # manual transactions: each migration is all-or-nothing
    try:
        return _apply(conn)
    finally:
        conn.isolation_level = previous_mode


def _apply(conn: sqlite3.Connection) -> int:
    version = current_version(conn)
    for number, step in enumerate(MIGRATIONS, start=1):
        if number <= version:
            continue
        conn.execute("BEGIN")
        try:
            step(conn)
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (number,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        version = number
    return version
