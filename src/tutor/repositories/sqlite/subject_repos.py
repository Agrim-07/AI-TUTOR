"""Subject-scoped SQLite repositories. Every query is filtered by (user_id, subject_code, scope)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from tutor.domain.models import (
    Attempt,
    Claim,
    ClaimStatus,
    Concept,
    ConceptOrigin,
    Lesson,
    LessonKind,
    MasteryRecord,
    MemoryLayer,
    MisconceptionRecord,
    ProgressStatus,
    PYQMatch,
    PYQPaper,
    PYQSolution,
    PYQStatus,
    PYQuestion,
    ReviewItem,
    SubjectRef,
    Verdict,
)
from tutor.repositories.base import (
    ArtifactRepository,
    AttemptRepository,
    ClaimRepository,
    ConceptRepository,
    DocumentRepository,
    LessonRepository,
    MasteryRepository,
    MisconceptionRepository,
    PYQRepository,
    ReviewRepository,
    SubjectStateRepository,
)
from tutor.repositories.sqlite.database import SQLiteDatabase

SCOPED = "user_id = ? AND subject_code = ? AND scope = ?"


def _key(ref: SubjectRef) -> tuple[str, str, str]:
    return (ref.user_id, ref.subject_code, ref.scope)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class _Scoped:
    """Shared constructor for subject-scoped repositories."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db


class SQLiteConceptRepository(_Scoped, ConceptRepository):
    """Concepts of one subject."""

    _COLUMNS = "concept_id, unit, topic, subtopic, origin, weightage, prerequisites, depth, est_minutes"

    def upsert_many(self, ref: SubjectRef, concepts: list[Concept]) -> None:
        """Insert or update concepts, keeping their original position."""
        with self._db.connect() as conn:
            start = conn.execute(f"SELECT COUNT(*) FROM concepts WHERE {SCOPED}", _key(ref)).fetchone()[0]
            for offset, c in enumerate(concepts):
                conn.execute(
                    "INSERT INTO concepts (user_id, subject_code, scope, concept_id, unit, topic, subtopic, origin,"
                    " weightage, prerequisites, depth, est_minutes, position) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
                    " ON CONFLICT (user_id, subject_code, scope, concept_id) DO UPDATE SET unit=excluded.unit,"
                    " topic=excluded.topic, subtopic=excluded.subtopic, origin=excluded.origin,"
                    " weightage=excluded.weightage, prerequisites=excluded.prerequisites, depth=excluded.depth,"
                    " est_minutes=excluded.est_minutes",
                    (
                        *_key(ref),
                        c.concept_id,
                        c.unit,
                        c.topic,
                        c.subtopic,
                        c.origin.value,
                        c.weightage,
                        json.dumps(list(c.prerequisites)),
                        c.depth,
                        c.est_minutes,
                        start + offset,
                    ),
                )

    def list(self, ref: SubjectRef) -> list[Concept]:
        """All concepts of one subject, in insertion order."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT {self._COLUMNS} FROM concepts WHERE {SCOPED} ORDER BY position",
                _key(ref),
            ).fetchall()
        return [_concept(row) for row in rows]

    def get(self, ref: SubjectRef, concept_id: str) -> Concept | None:
        """One concept, only if it belongs to this subject."""
        with self._db.connect() as conn:
            row = conn.execute(
                f"SELECT {self._COLUMNS} FROM concepts WHERE {SCOPED} AND concept_id = ?",
                (*_key(ref), concept_id),
            ).fetchone()
        return _concept(row) if row else None


def _concept(row: tuple) -> Concept:
    cid, unit, topic, subtopic, origin, weightage, prereq, depth, minutes = row
    return Concept(
        cid, unit, topic, subtopic, ConceptOrigin(origin), weightage, tuple(json.loads(prereq)), depth, minutes
    )


class SQLiteMasteryRepository(_Scoped, MasteryRepository):
    """Per-concept mastery rows."""

    _COLUMNS = "concept_id, score, attempts, progress, layer, layer_reason, updated_at, layer_since"

    def upsert(self, record: MasteryRecord) -> None:
        """Insert or update a mastery record (the concept must exist in the same subject)."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO mastery (user_id, subject_code, scope, concept_id, score, attempts, progress,"
                " layer, layer_reason, updated_at, layer_since) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    *_key(record.subject),
                    record.concept_id,
                    record.score,
                    record.attempts,
                    record.progress.value,
                    record.layer.value,
                    record.layer_reason,
                    record.updated_at.isoformat(),
                    record.layer_since,
                ),
            )

    def get(self, ref: SubjectRef, concept_id: str) -> MasteryRecord | None:
        """Mastery of one concept."""
        with self._db.connect() as conn:
            row = conn.execute(
                f"SELECT {self._COLUMNS} FROM mastery WHERE {SCOPED} AND concept_id = ?",
                (*_key(ref), concept_id),
            ).fetchone()
        return _mastery(ref, row) if row else None

    def for_subject(self, ref: SubjectRef) -> list[MasteryRecord]:
        """All mastery records of one subject."""
        with self._db.connect() as conn:
            rows = conn.execute(f"SELECT {self._COLUMNS} FROM mastery WHERE {SCOPED}", _key(ref)).fetchall()
        return [_mastery(ref, row) for row in rows]


def _mastery(ref: SubjectRef, row: tuple) -> MasteryRecord:
    cid, score, attempts, progress, layer, reason, updated, since = row
    return MasteryRecord(
        ref,
        cid,
        score,
        attempts,
        ProgressStatus(progress),
        MemoryLayer(layer),
        reason,
        datetime.fromisoformat(updated),
        since,
    )


class SQLiteAttemptRepository(_Scoped, AttemptRepository):
    """Answer history per concept."""

    def add(self, attempt: Attempt) -> None:
        """Append an attempt."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO attempts (user_id, subject_code, scope, concept_id, question, answer, verdict,"
                " reasoning_ok, misconception, created_at, ideas) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    *_key(attempt.subject),
                    attempt.concept_id,
                    attempt.question,
                    attempt.answer,
                    attempt.verdict.value if attempt.verdict else None,
                    None if attempt.reasoning_ok is None else int(attempt.reasoning_ok),
                    attempt.misconception,
                    attempt.created_at.isoformat(),
                    json.dumps(list(attempt.ideas)),
                ),
            )

    def for_concept(self, ref: SubjectRef, concept_id: str) -> list[Attempt]:
        """Attempts on one concept, oldest first."""
        return self._select(ref, " AND concept_id = ?", (concept_id,))

    def for_subject(self, ref: SubjectRef) -> list[Attempt]:
        """All attempts of one subject, oldest first."""
        return self._select(ref, "", ())

    def _select(self, ref: SubjectRef, extra: str, params: tuple) -> list[Attempt]:
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT concept_id, question, answer, verdict, reasoning_ok, misconception, created_at, ideas"
                f" FROM attempts WHERE {SCOPED}{extra} ORDER BY id",
                (*_key(ref), *params),
            ).fetchall()
        return [
            Attempt(
                ref,
                cid,
                q,
                a,
                Verdict(v) if v else None,
                None if ok is None else bool(ok),
                m,
                datetime.fromisoformat(created),
                tuple(json.loads(ideas)),
            )
            for cid, q, a, v, ok, m, created, ideas in rows
        ]


class SQLiteMisconceptionRepository(_Scoped, MisconceptionRepository):
    """P01 misconception records (append + resolve; never deleted)."""

    def add(self, record: MisconceptionRecord) -> int:
        """Store a record and return its id."""
        with self._db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO misconceptions (user_id, subject_code, scope, concept_id, student_response, verdict,"
                " misconception, correction, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    *_key(record.subject),
                    record.concept_id,
                    record.student_response,
                    record.verdict.value,
                    record.misconception,
                    record.correction,
                    record.created_at.isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    def for_subject(self, ref: SubjectRef, *, unresolved_only: bool = False) -> list[MisconceptionRecord]:
        """Records of one subject, oldest first."""
        extra = " AND resolved_at IS NULL" if unresolved_only else ""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT id, concept_id, student_response, verdict, misconception, correction, created_at, resolved_at,"
                f" retention_check_due FROM misconceptions WHERE {SCOPED}{extra} ORDER BY id",
                _key(ref),
            ).fetchall()
        return [
            MisconceptionRecord(ref, cid, resp, Verdict(v), m, corr, _dt(c), rid, _dt(res), _dt(due))  # type: ignore[arg-type]
            for rid, cid, resp, v, m, corr, c, res, due in rows
        ]

    def resolve(self, ref: SubjectRef, record_id: int, resolved_at: datetime, retention_check_due: datetime) -> None:
        """Mark resolved and schedule a retention check (the record is kept)."""
        with self._db.connect() as conn:
            conn.execute(
                f"UPDATE misconceptions SET resolved_at = ?, retention_check_due = ? WHERE {SCOPED} AND id = ?",
                (resolved_at.isoformat(), retention_check_due.isoformat(), *_key(ref), record_id),
            )


class SQLiteReviewRepository(_Scoped, ReviewRepository):
    """Spaced-revision items."""

    def upsert(self, item: ReviewItem) -> None:
        """Insert or update a review item."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO reviews (user_id, subject_code, scope, concept_id, due_at, state, deferrals)"
                " VALUES (?,?,?,?,?,?,?)",
                (*_key(item.subject), item.concept_id, item.due_at.isoformat(), json.dumps(item.state), item.deferrals),
            )

    def due(self, ref: SubjectRef, now: datetime, limit: int) -> list[ReviewItem]:
        """Due items of ONE subject only, earliest first."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT concept_id, due_at, state, deferrals FROM reviews WHERE {SCOPED} AND due_at <= ?"
                " ORDER BY due_at LIMIT ?",
                (*_key(ref), now.astimezone(UTC).isoformat(), limit),
            ).fetchall()
        return [ReviewItem(ref, cid, datetime.fromisoformat(d), json.loads(s), n) for cid, d, s, n in rows]


class SQLiteSubjectStateRepository(_Scoped, SubjectStateRepository):
    """Per-subject teaching state."""

    def load(self, ref: SubjectRef) -> dict[str, Any]:
        """Return saved state, or an empty dict."""
        with self._db.connect() as conn:
            row = conn.execute(f"SELECT data FROM subject_state WHERE {SCOPED}", _key(ref)).fetchone()
        return json.loads(row[0]) if row else {}

    def store(self, ref: SubjectRef, state: dict[str, Any]) -> None:
        """Persist state."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO subject_state (user_id, subject_code, scope, data) VALUES (?,?,?,?)",
                (*_key(ref), json.dumps(state)),
            )


class SQLiteArtifactRepository(_Scoped, ArtifactRepository):
    """Named JSON artifacts per subject."""

    def save(self, ref: SubjectRef, kind: str, data: dict[str, Any]) -> None:
        """Insert or replace the artifact of this kind."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO artifacts (user_id, subject_code, scope, kind, data, updated_at)"
                " VALUES (?,?,?,?,?,?)",
                (*_key(ref), kind, json.dumps(data, default=str), datetime.now(UTC).isoformat()),
            )

    def get(self, ref: SubjectRef, kind: str) -> dict[str, Any] | None:
        """Return the artifact or None."""
        with self._db.connect() as conn:
            row = conn.execute(
                f"SELECT data FROM artifacts WHERE {SCOPED} AND kind = ?",
                (*_key(ref), kind),
            ).fetchone()
        return json.loads(row[0]) if row else None


class SQLiteDocumentRepository(_Scoped, DocumentRepository):
    """Upload metadata."""

    def add(self, ref: SubjectRef, kind: str, filename: str, path: str, sha256: str) -> int:
        """Record an upload and return its id."""
        with self._db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO documents (user_id, subject_code, scope, kind, filename, path, sha256, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (*_key(ref), kind, filename, path, sha256, datetime.now(UTC).isoformat()),
            )
            return int(cursor.lastrowid)

    def list(self, ref: SubjectRef) -> list[dict[str, Any]]:
        """Uploads of one subject."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT id, kind, filename, path, sha256, created_at FROM documents WHERE {SCOPED} ORDER BY id",
                _key(ref),
            ).fetchall()
        keys = ("id", "kind", "filename", "path", "sha256", "created_at")
        return [dict(zip(keys, row, strict=True)) for row in rows]


class SQLiteLessonRepository(_Scoped, LessonRepository):
    """Taught chunks."""

    def add(self, lesson: Lesson) -> int:
        """Store a lesson and return its id."""
        with self._db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO lessons (user_id, subject_code, scope, concept_id, kind, content, model_id, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    *_key(lesson.subject),
                    lesson.concept_id,
                    lesson.kind.value,
                    lesson.content,
                    lesson.model_id,
                    lesson.created_at.isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    def for_subject(self, ref: SubjectRef) -> list[Lesson]:
        """Lessons of one subject, oldest first."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT id, concept_id, kind, content, model_id, created_at FROM lessons WHERE {SCOPED} ORDER BY id",
                _key(ref),
            ).fetchall()
        return [
            Lesson(ref, cid, LessonKind(kind), content, model, datetime.fromisoformat(created), lid)
            for lid, cid, kind, content, model, created in rows
        ]


class SQLiteClaimRepository(_Scoped, ClaimRepository):
    """Claims to verify."""

    def add_many(self, claims: list[Claim]) -> None:
        """Queue claims."""
        with self._db.connect() as conn:
            conn.executemany(
                "INSERT INTO claims (user_id, subject_code, scope, concept_id, lesson_id, claim, source_model, status,"
                " created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        *_key(c.subject),
                        c.concept_id,
                        c.lesson_id,
                        c.text,
                        c.source_model,
                        c.status.value,
                        c.created_at.isoformat(),
                    )
                    for c in claims
                ],
            )

    def for_subject(self, ref: SubjectRef, status: ClaimStatus | None = None) -> list[Claim]:
        """Claims of one subject, optionally filtered by status."""
        extra, params = (" AND status = ?", (status.value,)) if status else ("", ())
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT id, concept_id, lesson_id, claim, source_model, status, created_at, checked_by, check_note"
                f" FROM claims WHERE {SCOPED}{extra} ORDER BY id",
                (*_key(ref), *params),
            ).fetchall()
        return [
            Claim(ref, cid, lid, text, model, ClaimStatus(st), datetime.fromisoformat(created), claim_id, by, note)
            for claim_id, cid, lid, text, model, st, created, by, note in rows
        ]

    def record_check(self, ref: SubjectRef, claim_id: int, status: ClaimStatus, checked_by: str, note: str) -> None:
        """Store the Verifier's outcome (scoped: a claim of another subject is never touched)."""
        with self._db.connect() as conn:
            conn.execute(
                f"UPDATE claims SET status = ?, checked_by = ?, check_note = ? WHERE id = ? AND {SCOPED}",
                (status.value, checked_by, note, claim_id, *_key(ref)),
            )


class SQLitePYQRepository(_Scoped, PYQRepository):
    """Question papers, questions and solutions; every query is scoped to one subject."""

    _Q_COLUMNS = "id, paper_id, number, text, marks, status, match, concept_id, reason, group_id"

    def add_paper(self, paper: PYQPaper, questions: list[PYQuestion]) -> int:
        """Store a paper and its questions in one transaction."""
        with self._db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO pyq_papers (user_id, subject_code, scope, filename, source_code, exam, year, used_ocr,"
                " created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    *_key(paper.subject),
                    paper.filename,
                    paper.source_code,
                    paper.exam,
                    paper.year,
                    int(paper.used_ocr),
                    paper.created_at.isoformat(),
                ),
            )
            paper_id = int(cursor.lastrowid)
            conn.executemany(
                "INSERT INTO pyq_questions (user_id, subject_code, scope, paper_id, number, text, marks, status,"
                " match, concept_id, reason, group_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        *_key(paper.subject),
                        paper_id,
                        q.number,
                        q.text,
                        q.marks,
                        q.status.value,
                        q.match.value,
                        q.concept_id,
                        q.reason,
                        q.group_id,
                    )
                    for q in questions
                ],
            )
        return paper_id

    def papers(self, ref: SubjectRef) -> list[PYQPaper]:
        """Papers, oldest first."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT id, filename, source_code, exam, year, used_ocr, created_at FROM pyq_papers"
                f" WHERE {SCOPED} ORDER BY id",
                _key(ref),
            ).fetchall()
        return [
            PYQPaper(ref, name, code, exam, year, bool(ocr), datetime.fromisoformat(created), pid)
            for pid, name, code, exam, year, ocr, created in rows
        ]

    def questions(self, ref: SubjectRef) -> list[PYQuestion]:
        """Questions in upload order."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT {self._Q_COLUMNS} FROM pyq_questions WHERE {SCOPED} ORDER BY id", _key(ref)
            ).fetchall()
        return [
            PYQuestion(ref, paper, number, text, marks, PYQStatus(status), PYQMatch(match), concept, reason, group, qid)
            for qid, paper, number, text, marks, status, match, concept, reason, group in rows
        ]

    def update(self, question: PYQuestion) -> None:
        """Save text, marks, review state and mapping of one question."""
        with self._db.connect() as conn:
            conn.execute(
                "UPDATE pyq_questions SET text = ?, marks = ?, status = ?, match = ?, concept_id = ?, reason = ?,"
                f" group_id = ? WHERE {SCOPED} AND id = ?",
                (
                    question.text,
                    question.marks,
                    question.status.value,
                    question.match.value,
                    question.concept_id,
                    question.reason,
                    question.group_id,
                    *_key(question.subject),
                    question.question_id,
                ),
            )

    def delete_question(self, ref: SubjectRef, question_id: int) -> bool:
        """Remove one question of this subject."""
        with self._db.connect() as conn:
            cursor = conn.execute(f"DELETE FROM pyq_questions WHERE {SCOPED} AND id = ?", (*_key(ref), question_id))
        return cursor.rowcount > 0

    def save_solution(self, solution: PYQSolution) -> None:
        """Insert or replace the solution of one group."""
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pyq_solutions (user_id, subject_code, scope, group_id, marks, content,"
                " model_id, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    *_key(solution.subject),
                    solution.group_id,
                    solution.marks,
                    solution.content,
                    solution.model_id,
                    solution.created_at.isoformat(),
                ),
            )

    def solutions(self, ref: SubjectRef) -> dict[tuple[int, int], PYQSolution]:
        """Solutions by (group id, marks)."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT group_id, marks, content, model_id, created_at FROM pyq_solutions WHERE {SCOPED}", _key(ref)
            ).fetchall()
        return {
            (group, marks): PYQSolution(ref, group, marks, content, model, datetime.fromisoformat(created))
            for group, marks, content, model, created in rows
        }
