"""Repository interfaces. SQLite is the default; DynamoDB is a drop-in (Stage 11).

ISP: each store gets its own small interface, so a consumer that only needs mastery
never depends on trace or cache methods.

P08 isolation: every learning-data method takes a SubjectRef (user + subject code + scope).
There is deliberately no method that reads learning data across users or subjects, so
isolation is enforced by the repository API itself, not by prompts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from tutor.domain.models import (
    Attempt,
    Claim,
    ClaimStatus,
    Concept,
    Lesson,
    MasteryRecord,
    MisconceptionRecord,
    PYQPaper,
    PYQSolution,
    PYQuestion,
    ReviewItem,
    Subject,
    SubjectRef,
    UserProfile,
    UserSettings,
)

# ---------------------------------------------------------------- user level


class ProfileRepository(ABC):
    """Learner profiles, keyed by user id."""

    @abstractmethod
    def get(self, user_id: str) -> UserProfile | None:
        """Return the profile or None if the user is new."""

    @abstractmethod
    def save(self, profile: UserProfile) -> None:
        """Insert or replace a profile."""

    @abstractmethod
    def delete_user(self, user_id: str) -> None:
        """Remove every record for the user in every table (right to delete)."""


class SessionStateRepository(ABC):
    """User-level conversation state (profile interview progress)."""

    @abstractmethod
    def load(self, user_id: str) -> dict[str, Any]:
        """Return saved state, or an empty dict."""

    @abstractmethod
    def store(self, user_id: str, state: dict[str, Any]) -> None:
        """Persist state."""


class UserSettingsRepository(ABC):
    """Timezone, inactivity threshold, active subject and session counter."""

    @abstractmethod
    def get(self, user_id: str) -> UserSettings:
        """Return settings, with defaults for a new user."""

    @abstractmethod
    def save(self, settings: UserSettings) -> None:
        """Insert or replace settings."""


class SubjectRepository(ABC):
    """The subjects a learner has registered."""

    @abstractmethod
    def ensure(self, subject: Subject) -> None:
        """Register the subject if new (never resets existing data)."""

    @abstractmethod
    def get(self, ref: SubjectRef) -> Subject | None:
        """Return one subject."""

    @abstractmethod
    def list_for_user(self, user_id: str) -> list[Subject]:
        """All subjects of one user."""


class TraceRepository(ABC):
    """Structured agent-step traces."""

    @abstractmethod
    def append(
        self, user_id: str, agent: str, step: str, payload: dict[str, Any], subject_code: str | None = None
    ) -> None:
        """Record one agent step. Payload must already exclude user-uploaded material."""


class CacheRepository(ABC):
    """Key/value cache with expiry (used by the verified-knowledge cache: open sources only)."""

    @abstractmethod
    def get(self, namespace: str, key: str) -> dict[str, Any] | None:
        """Return a non-expired value or None."""

    @abstractmethod
    def put(self, namespace: str, key: str, value: dict[str, Any], ttl_seconds: int) -> None:
        """Store a value with a time-to-live."""


# ------------------------------------------------------------- subject level


class ConceptRepository(ABC):
    """The central concept entity per subject."""

    @abstractmethod
    def upsert_many(self, ref: SubjectRef, concepts: list[Concept]) -> None:
        """Insert or update concepts of one subject."""

    @abstractmethod
    def list(self, ref: SubjectRef) -> list[Concept]:
        """All concepts of one subject, in insertion order."""

    @abstractmethod
    def get(self, ref: SubjectRef, concept_id: str) -> Concept | None:
        """One concept, only if it belongs to this subject."""


class MasteryRepository(ABC):
    """Per-concept progress and memory layer (single source of truth)."""

    @abstractmethod
    def upsert(self, record: MasteryRecord) -> None:
        """Insert or update a mastery record."""

    @abstractmethod
    def get(self, ref: SubjectRef, concept_id: str) -> MasteryRecord | None:
        """Mastery of one concept."""

    @abstractmethod
    def for_subject(self, ref: SubjectRef) -> list[MasteryRecord]:
        """All mastery records of one subject."""


class AttemptRepository(ABC):
    """Answered check questions (evidence for memory layers)."""

    @abstractmethod
    def add(self, attempt: Attempt) -> None:
        """Append an attempt."""

    @abstractmethod
    def for_concept(self, ref: SubjectRef, concept_id: str) -> list[Attempt]:
        """Attempts on one concept, oldest first."""

    @abstractmethod
    def for_subject(self, ref: SubjectRef) -> list[Attempt]:
        """All attempts of one subject, oldest first."""


class MisconceptionRepository(ABC):
    """P01 misconception records; never deleted."""

    @abstractmethod
    def add(self, record: MisconceptionRecord) -> int:
        """Store a record and return its id."""

    @abstractmethod
    def for_subject(self, ref: SubjectRef, *, unresolved_only: bool = False) -> list[MisconceptionRecord]:
        """Records of one subject, oldest first."""

    @abstractmethod
    def resolve(self, ref: SubjectRef, record_id: int, resolved_at: datetime, retention_check_due: datetime) -> None:
        """Mark resolved and schedule a retention check (the record is kept)."""


class ReviewRepository(ABC):
    """Spaced-revision schedule per concept."""

    @abstractmethod
    def upsert(self, item: ReviewItem) -> None:
        """Insert or update a review item."""

    @abstractmethod
    def due(self, ref: SubjectRef, now: datetime, limit: int) -> list[ReviewItem]:
        """Due items of ONE subject only, earliest first."""


class SubjectStateRepository(ABC):
    """Per-subject teaching state, so switching subjects never resets another subject."""

    @abstractmethod
    def load(self, ref: SubjectRef) -> dict[str, Any]:
        """Return saved state, or an empty dict."""

    @abstractmethod
    def store(self, ref: SubjectRef, state: dict[str, Any]) -> None:
        """Persist state."""


class ArtifactRepository(ABC):
    """Named JSON artifacts per subject (deep analysis, study plan, ...)."""

    @abstractmethod
    def save(self, ref: SubjectRef, kind: str, data: dict[str, Any]) -> None:
        """Insert or replace the artifact of this kind."""

    @abstractmethod
    def get(self, ref: SubjectRef, kind: str) -> dict[str, Any] | None:
        """Return the artifact or None."""


class DocumentRepository(ABC):
    """Metadata of a user's uploaded documents (files live in per-user storage)."""

    @abstractmethod
    def add(self, ref: SubjectRef, kind: str, filename: str, path: str, sha256: str) -> int:
        """Record an upload and return its id."""

    @abstractmethod
    def list(self, ref: SubjectRef) -> list[dict[str, Any]]:
        """Uploads of one subject."""


class LessonRepository(ABC):
    """Taught chunks per subject."""

    @abstractmethod
    def add(self, lesson: Lesson) -> int:
        """Store a lesson and return its id."""

    @abstractmethod
    def for_subject(self, ref: SubjectRef) -> list[Lesson]:
        """Lessons of one subject, oldest first."""


class ClaimRepository(ABC):
    """Claims to verify (consumed by the Stage 8 Verifier)."""

    @abstractmethod
    def add_many(self, claims: list[Claim]) -> None:
        """Queue claims."""

    @abstractmethod
    def for_subject(self, ref: SubjectRef, status: ClaimStatus | None = None) -> list[Claim]:
        """Claims of one subject, optionally filtered by status."""

    @abstractmethod
    def record_check(self, ref: SubjectRef, claim_id: int, status: ClaimStatus, checked_by: str, note: str) -> None:
        """Store the Verifier's outcome for one claim of this subject."""


class PYQRepository(ABC):
    """Question papers, extracted questions and solutions of ONE target subject (P08)."""

    @abstractmethod
    def add_paper(self, paper: PYQPaper, questions: list[PYQuestion]) -> int:
        """Store a paper with its extracted questions (their paper_id is filled in); return the paper id."""

    @abstractmethod
    def papers(self, ref: SubjectRef) -> list[PYQPaper]:
        """Papers of one subject, oldest first."""

    @abstractmethod
    def questions(self, ref: SubjectRef) -> list[PYQuestion]:
        """Questions of one subject in upload order."""

    @abstractmethod
    def update(self, question: PYQuestion) -> None:
        """Save a changed question (matched by question_id within the subject)."""

    @abstractmethod
    def delete_question(self, ref: SubjectRef, question_id: int) -> bool:
        """Remove one question; False if it does not exist in this subject."""

    @abstractmethod
    def save_solution(self, solution: PYQSolution) -> None:
        """Store (or replace) the solution of one question group at one mark value."""

    @abstractmethod
    def solutions(self, ref: SubjectRef) -> dict[tuple[int, int], PYQSolution]:
        """Solutions by (group id, marks): the same question asked for 2 and for 10 marks gets two answers."""
