"""Core domain value objects shared by every layer.

These types carry no behaviour that depends on I/O, so every other module
can depend on them without creating cycles (DIP: details depend on the domain).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


class StudentType(StrEnum):
    """Who the learner is; drives which profile questions are asked."""

    COLLEGE = "college"
    EXAM = "exam"


class TopicOrigin(StrEnum):
    """Where a syllabus topic came from (layered scope)."""

    OFFICIAL = "official"
    TAUGHT_IN_CLASS = "taught-in-class"


class ProvenanceKind(StrEnum):
    """Label attached to every explanation, definition and answer."""

    USER_MATERIAL = "user-material"
    OPEN_SOURCE = "open-source"
    MODEL_ONLY = "model-only (unverified)"


class TrustTier(StrEnum):
    """Trust assigned to a retrieved passage; higher tiers win conflicts."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Verdict(StrEnum):
    """Assessor verdict on a student's answer."""

    UNDERSTOOD = "understood"
    PARTLY = "partly understood"
    MISUNDERSTOOD = "misunderstood"


class ClaimStatus(StrEnum):
    """Verifier outcome for one factual claim."""

    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class Provenance:
    """Where a piece of content came from."""

    kind: ProvenanceKind
    title: str | None = None
    url: str | None = None
    page: int | None = None


@dataclass
class UserProfile:
    """Only the facts the planner and teacher actually need."""

    user_id: str
    is_adult_confirmed: bool = False
    student_type: StudentType | None = None
    course: str | None = None
    year_or_semester: str | None = None
    exam: str | None = None
    target_subject_code: str | None = None
    goal: str | None = None
    deadline: str | None = None
    daily_minutes: int | None = None
    prior_knowledge: str | None = None


@dataclass(frozen=True)
class Topic:
    """One node of a curriculum scope."""

    topic_id: str
    unit: str
    title: str
    origin: TopicOrigin = TopicOrigin.OFFICIAL
    subtopics: tuple[str, ...] = ()
    weightage: float = 0.0


@dataclass(frozen=True)
class Passage:
    """A retrieved piece of source text, always treated as untrusted data."""

    text: str
    provenance: Provenance
    trust: TrustTier


@dataclass(frozen=True)
class ConceptRubric:
    """Required ideas for understanding-based grading (not a model sentence)."""

    required_ideas: tuple[str, ...]
    common_misconceptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckQuestion:
    """A check question generated only from verified chunk content."""

    question_id: str
    kind: str  # "mcq" | "short" | "trace" | "transfer" | "discuss"
    prompt: str
    rubric: ConceptRubric
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdeaJudgement:
    """Whether one required idea was shown, with the supporting student quote."""

    idea: str
    present: bool
    evidence: str | None = None


@dataclass(frozen=True)
class GradeResult:
    """Assessor output for one answer."""

    verdict: Verdict
    judgements: tuple[IdeaJudgement, ...]
    misconception: str | None = None

    @property
    def missing_ideas(self) -> list[str]:
        """Ideas the student did not demonstrate."""
        return [j.idea for j in self.judgements if not j.present]


@dataclass
class MasteryRecord:
    """Per-subtopic mastery with timestamps (feeds planner and Phase 2 SRS)."""

    user_id: str
    topic_id: str
    score: float
    attempts: int = 0
    updated_at: datetime = field(default_factory=utc_now)
