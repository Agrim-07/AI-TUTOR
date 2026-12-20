"""Core domain value objects shared by every layer.

These types carry no behaviour that depends on I/O, so every other module
can depend on them without creating cycles (DIP: details depend on the domain).
"""

from __future__ import annotations

import re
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
    """Verifier outcome for one factual claim (UNVERIFIED until the Verifier runs).

    Honest labels: CROSS_CHECKED means a second, different model agreed, which is not proof.
    VERIFIED is reserved for a check against a cited source (not built yet).
    """

    UNVERIFIED = "unverified"
    CROSS_CHECKED = "cross-checked"  # a second model family agreed; no source consulted
    UNSURE = "unsure"  # the second model could not tell
    CONFLICTING = "conflicting"  # the second model disagreed (its correction is in the note)
    VERIFIED = "verified"  # reserved: confirmed against a cited source
    UNSUPPORTED = "unsupported"  # reserved: no source supports it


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
    misconception_evidence: str | None = None  # the student's own words that state it
    attempted: bool = True  # False: the grader thinks the text is not an attempt to answer at all

    @property
    def missing_ideas(self) -> list[str]:
        """Ideas the student did not demonstrate."""
        return [j.idea for j in self.judgements if not j.present]


SUBJECT_CODE_MAX = 40
SLUG_MAX = 60
_SPACES = re.compile(r"\s+")
_NON_SLUG = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    """Lower-case ASCII slug used to build stable concept ids."""
    return _NON_SLUG.sub("-", text.lower()).strip("-")[:SLUG_MAX] or "x"


def normalize_subject_code(code: str) -> str:
    """Canonical form of a subject code: upper case, single spaces ('tcs  514' -> 'TCS 514')."""
    return _SPACES.sub(" ", code.strip().upper())


def make_scope(institution: str = "", course: str = "", syllabus_version: str = "") -> str:
    """Build the scope qualifier that separates same-code subjects across institutions/courses/versions."""
    parts = [("inst", institution), ("course", course), ("v", syllabus_version)]
    return "|".join(f"{k}={_SPACES.sub(' ', v.strip().lower())}" for k, v in parts if v.strip())


@dataclass(frozen=True)
class SubjectRef:
    """Identity of one learner's subject. Every learning-data row is keyed by this (P08 isolation).

    Subjects are identified by CODE, never by name: two subjects may share a name.
    """

    user_id: str
    subject_code: str
    scope: str = ""

    def __post_init__(self) -> None:
        code = normalize_subject_code(self.subject_code)
        if not self.user_id.strip():
            raise ValueError("user_id is required")
        if not code or len(code) > SUBJECT_CODE_MAX:
            raise ValueError("subject_code is required (max 40 characters)")
        object.__setattr__(self, "subject_code", code)


class SubjectKind(StrEnum):
    """College subject (by code) or exam stage."""

    COLLEGE = "college"
    EXAM = "exam"


@dataclass(frozen=True)
class Subject:
    """A registered subject for a learner."""

    ref: SubjectRef
    kind: SubjectKind
    title: str = ""
    institution: str = ""
    course: str = ""
    syllabus_version: str = ""


class ConceptOrigin(StrEnum):
    """Provenance of a concept in the combined scope."""

    OFFICIAL = "official"
    TAUGHT_IN_CLASS = "taught-in-class"
    LEARNER_REQUEST = "learner-request"  # outside the syllabus; taught only on explicit request


@dataclass(frozen=True)
class Concept:
    """The central learning entity (under unit > topic > subtopic).

    Assessments, misconceptions, memory layers and revision schedules all reference a concept.
    """

    concept_id: str
    unit: str
    topic: str
    subtopic: str = ""
    origin: ConceptOrigin = ConceptOrigin.OFFICIAL
    weightage: float = 0.0
    prerequisites: tuple[str, ...] = ()
    depth: str = ""
    est_minutes: int = 0

    @property
    def title(self) -> str:
        """Most specific name of the concept."""
        return self.subtopic or self.topic


class ProgressStatus(StrEnum):
    """What has been covered (kept separate from retained understanding)."""

    NOT_STARTED = "not started"
    TAUGHT = "taught"
    PRACTISED = "practised"


class MemoryLayer(StrEnum):
    """Retained understanding per concept (P05). Needs evidence from two or more answers over time."""

    UNKNOWN = "not enough evidence"
    A = "A: consistent"
    B = "B: mostly correct"
    C = "C: frequently wrong"
    D = "D: persistent misunderstanding"


@dataclass
class MasteryRecord:
    """Per-concept mastery: the single source of truth for progress and memory layer."""

    subject: SubjectRef
    concept_id: str
    score: float = 0.0
    attempts: int = 0
    progress: ProgressStatus = ProgressStatus.NOT_STARTED
    layer: MemoryLayer = MemoryLayer.UNKNOWN
    layer_reason: str = ""
    updated_at: datetime = field(default_factory=utc_now)
    layer_since: int = 0  # independent answers counted when the layer last changed (P05 hysteresis)


@dataclass(frozen=True)
class Attempt:
    """One answered check question (evidence for memory layers)."""

    subject: SubjectRef
    concept_id: str
    question: str
    answer: str
    verdict: Verdict | None
    reasoning_ok: bool | None = None
    misconception: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    ideas: tuple[str, ...] = ()


@dataclass(frozen=True)
class MisconceptionRecord:
    """P01: a wrong or partial answer. Never deleted; resolution only schedules retention checks."""

    subject: SubjectRef
    concept_id: str
    student_response: str
    verdict: Verdict
    misconception: str
    correction: str
    created_at: datetime = field(default_factory=utc_now)
    record_id: int | None = None
    resolved_at: datetime | None = None
    retention_check_due: datetime | None = None


@dataclass(frozen=True)
class ReviewItem:
    """Spaced-revision state for one concept (scheduler state is opaque JSON)."""

    subject: SubjectRef
    concept_id: str
    due_at: datetime
    state: dict = field(default_factory=dict)
    deferrals: int = 0


DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_INACTIVITY_MINUTES = 30


@dataclass
class UserSettings:
    """Per-user preferences that are not part of the learner profile."""

    user_id: str
    timezone: str = DEFAULT_TIMEZONE
    inactivity_minutes: int = DEFAULT_INACTIVITY_MINUTES
    active_subject_code: str | None = None
    active_scope: str = ""
    last_active_at: datetime | None = None
    session_no: int = 0

    def active_subject(self) -> SubjectRef | None:
        """The subject the user is currently studying, if any."""
        if not self.active_subject_code:
            return None
        return SubjectRef(self.user_id, self.active_subject_code, self.active_scope)


class LessonKind(StrEnum):
    """Why a chunk was written."""

    TEACH = "teach"
    GAP = "gap re-teach"
    SOLUTION = "pyq solution"  # stored so its claims reach the Verifier; never printed in the notes PDF


@dataclass(frozen=True)
class Lesson:
    """A taught chunk, kept for notes PDFs and claim verification."""

    subject: SubjectRef
    concept_id: str
    kind: LessonKind
    content: str
    model_id: str
    created_at: datetime = field(default_factory=utc_now)
    lesson_id: int | None = None


@dataclass(frozen=True)
class Claim:
    """A factual claim from a Writer chunk, queued for the Stage 8 Verifier."""

    subject: SubjectRef
    concept_id: str
    lesson_id: int
    text: str
    source_model: str
    status: ClaimStatus = ClaimStatus.UNVERIFIED
    created_at: datetime = field(default_factory=utc_now)
    claim_id: int | None = None
    checked_by: str = ""  # model id of the checker, empty until checked
    check_note: str = ""  # the checker's one-line correction or doubt


# ---------------------------------------------------------------- PYQ mapper (Stage 6)


class PYQStatus(StrEnum):
    """Review state of an extracted question: the learner checks extraction before mapping."""

    EXTRACTED = "extracted"
    CONFIRMED = "confirmed"


class PYQMatch(StrEnum):
    """Whether a question falls within the TARGET subject's scope (the only criterion)."""

    PENDING = "pending"
    IN_SCOPE = "in_scope"
    NOT_IN_SYLLABUS = "not_in_syllabus"


@dataclass(frozen=True)
class PYQPaper:
    """One uploaded question paper (from ANY subject code), stored under the target subject."""

    subject: SubjectRef
    filename: str
    source_code: str = ""
    exam: str = ""
    year: int | None = None
    used_ocr: bool = False
    created_at: datetime = field(default_factory=utc_now)
    paper_id: int | None = None

    @property
    def tag(self) -> str:
        """Source tag shown next to every question, e.g. 'TCS 514 · 2023'."""
        parts = [p for p in (self.exam, self.source_code, str(self.year) if self.year else "") if p]
        return " · ".join(parts) or self.filename


@dataclass(frozen=True)
class PYQuestion:
    """One question from a paper, with its mapping onto the target syllabus."""

    subject: SubjectRef
    paper_id: int
    number: str
    text: str
    marks: int | None = None
    status: PYQStatus = PYQStatus.EXTRACTED
    match: PYQMatch = PYQMatch.PENDING
    concept_id: str | None = None
    reason: str = ""
    group_id: int | None = None
    question_id: int | None = None


@dataclass(frozen=True)
class PYQSolution:
    """A marks-aware model answer for one de-duplicated question group (AI-generated, unverified)."""

    subject: SubjectRef
    group_id: int
    marks: int
    content: str
    model_id: str
    created_at: datetime = field(default_factory=utc_now)
