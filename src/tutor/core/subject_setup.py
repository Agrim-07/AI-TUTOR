"""Registering, importing and switching subjects. Switching never resets another subject's history."""

from __future__ import annotations

from pathlib import Path

from tutor.curriculum.exam_config import ExamCatalog
from tutor.domain.models import (
    ConceptOrigin,
    StudentType,
    Subject,
    SubjectKind,
    SubjectRef,
    UserProfile,
    UserSettings,
    make_scope,
    normalize_subject_code,
)
from tutor.ingestion.syllabus_model import ParsedSyllabus
from tutor.ingestion.syllabus_parser import parse_syllabus
from tutor.repositories.base import ConceptRepository, SubjectRepository, UserSettingsRepository


class SubjectSetup:
    """Creates the subject for a profile and knows the demo samples and exam configs."""

    def __init__(
        self,
        subjects: SubjectRepository,
        concepts: ConceptRepository,
        settings: UserSettingsRepository,
        exams: ExamCatalog,
        samples_dir: Path,
    ) -> None:
        self._subjects = subjects
        self._concepts = concepts
        self._settings = settings
        self._exams = exams
        self._samples_dir = samples_dir

    def subject_for_profile(self, profile: UserProfile) -> Subject:
        """Build the Subject described by a completed profile."""
        if profile.student_type is StudentType.EXAM:
            config = self._exams.find(profile.exam or "")
            code = config.code if config else normalize_subject_code(profile.exam or "EXAM")
            return Subject(SubjectRef(profile.user_id, code), SubjectKind.EXAM, title=profile.exam or code)
        scope = make_scope(course=profile.course or "")
        ref = SubjectRef(profile.user_id, profile.target_subject_code or "UNASSIGNED", scope)
        return Subject(ref, SubjectKind.COLLEGE, course=profile.course or "")

    def activate(self, settings: UserSettings, subject: Subject) -> None:
        """Register (if new) and make it the active subject."""
        self._subjects.ensure(subject)
        settings.active_subject_code = subject.ref.subject_code
        settings.active_scope = subject.ref.scope
        self._settings.save(settings)

    def find_user_subject(self, user_id: str, code: str) -> Subject | None:
        """A subject the user already registered, matched by code."""
        wanted = normalize_subject_code(code)
        return next((s for s in self._subjects.list_for_user(user_id) if s.ref.subject_code == wanted), None)

    def list_subjects(self, user_id: str) -> list[Subject]:
        """All of the user's subjects."""
        return self._subjects.list_for_user(user_id)

    def has_scope(self, ref: SubjectRef) -> bool:
        """True once the subject has syllabus concepts (learner requests alone are not a scope)."""
        return any(c.origin is not ConceptOrigin.LEARNER_REQUEST for c in self._concepts.list(ref))

    def exam_syllabus(self, code: str) -> ParsedSyllabus | None:
        """Scope for an exam code from its config file, if one exists."""
        config = self._exams.find(code)
        return config.syllabus if config else None

    def subject_for_code(self, user_id: str, code: str, course: str = "") -> Subject:
        """A new subject from a typed code: an exam if a config matches, otherwise a college subject."""
        config = self._exams.find(code)
        if config:
            return Subject(SubjectRef(user_id, config.code), SubjectKind.EXAM, title=config.exam)
        return Subject(SubjectRef(user_id, code, make_scope(course=course)), SubjectKind.COLLEGE, course=course)

    def sample_syllabus_text(self, code: str) -> str | None:
        """Demo syllabus shipped for this code (samples/syllabus/<CODE>_*.txt), if any."""
        prefix = normalize_subject_code(code).replace(" ", "-")
        for path in sorted(self._samples_dir.glob(f"{prefix}_*.txt")):
            text = path.read_text(encoding="utf-8")
            if parse_syllabus(text).topic_count():
                return text
        return None
