"""Notes and Q&A PDFs for the ACTIVE subject only (P08), with honest provenance labels.

Notes: every taught chunk in syllabus order, labelled model-only (unverified) with the model name,
plus the queued claims and their status. Q&A: every check question, the learner's answer, verdict,
key ideas and misconceptions. Nothing from another subject or user can appear (repository scoping).
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from tutor.core.pyq_export import PYQDocuments
from tutor.domain.models import (
    Attempt,
    ClaimStatus,
    Concept,
    ConceptOrigin,
    Lesson,
    LessonKind,
    MemoryLayer,
    Provenance,
    ProvenanceKind,
    SubjectRef,
)
from tutor.rendering.base import DocSection
from tutor.rendering.pdf import PAGE_BREAK, ReportLabRenderer
from tutor.repositories.base import (
    AttemptRepository,
    ClaimRepository,
    ConceptRepository,
    LessonRepository,
    MasteryRepository,
)

PRIVACY_NOTE = "Private to you. Never shared with other users and never used to train any model."
NOTES_DISCLAIMER = (
    "AI-generated study notes from a local model. Statements are UNVERIFIED until checked against a source; "
    "the 'Claims to verify' section lists them. Cross-check with your textbook before an exam. " + PRIVACY_NOTE
)
QA_DISCLAIMER = (
    "Your check questions and answers. Verdicts and key ideas come from a local model and can be wrong; "
    "if a verdict looks unfair, re-ask in chat. " + PRIVACY_NOTE
)
PYQ_DISCLAIMER = (
    "Questions from YOUR uploaded papers that fall within this subject's syllabus, grouped by unit and topic "
    "with their source tags. Mapping was done by a local model: check the topic placement. " + PRIVACY_NOTE
)
SOLUTIONS_DISCLAIMER = (
    "AI-generated, verify before relying on it. Model answers sized by marks from config/mark_bands.yaml, "
    "written by a local model in its own words. Their factual claims are queued for verification. " + PRIVACY_NOTE
)
EMPTY_NOTE = "Nothing here yet. Study a topic in chat (type 'next'), then download again."


class ExportKind(StrEnum):
    """Downloadable documents."""

    NOTES = "notes"
    QA = "qa"
    PYQ = "pyq"
    SOLUTIONS = "solutions"


@dataclass(frozen=True)
class ExportedFile:
    """A rendered document ready to send."""

    filename: str
    data: bytes


class ExportService:
    """Builds DocSections from subject data and renders them (SRP: no channel or HTTP knowledge)."""

    def __init__(
        self,
        concepts: ConceptRepository,
        lessons: LessonRepository,
        attempts: AttemptRepository,
        claims: ClaimRepository,
        mastery: MasteryRepository,
        renderer: ReportLabRenderer,
        pyq_documents: PYQDocuments | None = None,
    ) -> None:
        self._pyq = pyq_documents
        self._concepts = concepts
        self._lessons = lessons
        self._attempts = attempts
        self._claims = claims
        self._mastery = mastery
        self._renderer = renderer

    def export(self, ref: SubjectRef, kind: ExportKind, now: datetime) -> ExportedFile:
        """Render one document for the subject."""
        stamp = f"{now:%d %b %Y}"
        safe_code = ref.subject_code.replace(" ", "-")
        if kind is ExportKind.NOTES:
            title = f"{ref.subject_code}: study notes ({stamp})"
            data = self._renderer.render_bytes(title, self.notes_sections(ref), disclaimer=NOTES_DISCLAIMER)
        elif kind is ExportKind.QA:
            title = f"{ref.subject_code}: questions and answers ({stamp})"
            data = self._renderer.render_bytes(title, self.qa_sections(ref), disclaimer=QA_DISCLAIMER)
        elif kind is ExportKind.PYQ and self._pyq is not None:
            title = f"{ref.subject_code}: previous-year questions by topic ({stamp})"
            data = self._renderer.render_bytes(title, self._pyq.pyq_sections(ref), disclaimer=PYQ_DISCLAIMER)
        elif kind is ExportKind.SOLUTIONS and self._pyq is not None:
            title = f"{ref.subject_code}: PYQ solutions, marks-aware ({stamp})"
            data = self._renderer.render_bytes(title, self._pyq.solution_sections(ref), disclaimer=SOLUTIONS_DISCLAIMER)
        else:
            raise ValueError(f"export '{kind.value}' is not configured")
        return ExportedFile(f"{safe_code}_{kind.value}.pdf", data)

    # ------------------------------------------------------------------ notes

    def notes_sections(self, ref: SubjectRef) -> list[DocSection]:
        """Units > topics > lessons, then the claims appendix."""
        lessons_by_concept: dict[str, list[Lesson]] = defaultdict(list)
        for lesson in self._lessons.for_subject(ref):
            if lesson.kind is not LessonKind.SOLUTION:  # solutions have their own PDF
                lessons_by_concept[lesson.concept_id].append(lesson)
        if not lessons_by_concept:
            return [DocSection("", EMPTY_NOTE)]
        mastery = {m.concept_id: m for m in self._mastery.for_subject(ref)}
        sections = []
        for unit, concepts in _by_unit(self._concepts.list(ref)).items():
            children = []
            for concept in concepts:
                lessons = lessons_by_concept.get(concept.concept_id)
                if not lessons:
                    continue
                record = mastery.get(concept.concept_id)
                layer = record.layer if record else MemoryLayer.UNKNOWN
                status = f"Progress: {record.progress.value if record else 'not started'} · Memory layer: {layer.value}"
                lesson_sections = [
                    DocSection(
                        "Re-explained (the part you missed)" if lesson.kind is LessonKind.GAP else "",
                        lesson.content,
                        Provenance(ProvenanceKind.MODEL_ONLY, title=f"written by {lesson.model_id}"),
                    )
                    for lesson in lessons
                ]
                children.append(DocSection(concept.title, status, children=lesson_sections))
            if children:
                sections.append(DocSection(unit, "", children=children))
        return [*sections, DocSection(PAGE_BREAK, ""), self._claims_section(ref)]

    def _claims_section(self, ref: SubjectRef) -> DocSection:
        claims = self._claims.for_subject(ref)
        if not claims:
            return DocSection("Claims to verify", "No factual claims recorded yet.")
        counts = Counter(c.status for c in claims)
        titles = {c.concept_id: c.title for c in self._concepts.list(ref)}
        grouped: OrderedDict[str, list[str]] = OrderedDict()
        for claim in claims:
            note = f" (second model's view, which may also be wrong: {claim.check_note})" if claim.check_note else ""
            grouped.setdefault(titles.get(claim.concept_id, claim.concept_id), []).append(
                f"- [{claim.status.value}] {claim.text}{note}"
            )
        summary = ", ".join(f"{counts[s]} {s.value}" for s in ClaimStatus if counts[s])
        intro = (
            f"{len(claims)} factual statements were extracted from your notes and PYQ solutions ({summary}). "
            "'cross-checked' means a second, different AI model agreed; it is not proof. 'conflicting' means "
            "it disagreed: check that statement in your textbook (the second model's own view is shown, and it "
            "can be wrong too). None has been checked against a cited source yet."
        )
        return DocSection(
            "Claims to verify",
            intro,
            children=[DocSection(title, "\n".join(lines)) for title, lines in grouped.items()],
        )

    # ------------------------------------------------------------------ Q&A

    def qa_sections(self, ref: SubjectRef) -> list[DocSection]:
        """One section per concept, one entry per answered question."""
        attempts_by_concept: dict[str, list[Attempt]] = defaultdict(list)
        for attempt in self._attempts.for_subject(ref):
            attempts_by_concept[attempt.concept_id].append(attempt)
        if not attempts_by_concept:
            return [DocSection("", EMPTY_NOTE)]
        sections = []
        for concept in [c for cs in _by_unit(self._concepts.list(ref)).values() for c in cs]:
            attempts = attempts_by_concept.get(concept.concept_id)
            if attempts:
                entries = [_qa_entry(i, a) for i, a in enumerate(attempts, start=1)]
                sections.append(DocSection(f"{concept.unit} › {concept.title}", "", children=entries))  # noqa: RUF001
        return sections


def _qa_entry(number: int, attempt: Attempt) -> DocSection:
    verdict = attempt.verdict.value if attempt.verdict else "said they did not know"
    lines = [
        f"**Your answer:** {attempt.answer}",
        f"**Verdict:** {verdict} ({attempt.created_at:%d %b %Y})",
    ]
    if attempt.reasoning_ok is False and attempt.verdict is not None:
        lines.append("**Note:** the reasoning contained an error, so this does not count as full understanding yet.")
    if attempt.misconception:
        lines.append(f"**Misconception to fix:** {attempt.misconception}")
    if attempt.ideas:
        lines.append("**Key ideas a full answer shows:**")
        lines += [f"- {idea}" for idea in attempt.ideas]
    return DocSection(
        f"Q{number}. {attempt.question}",
        "\n".join(lines),
        Provenance(ProvenanceKind.MODEL_ONLY, title="question, verdict and key ideas by a local model"),
    )


def _by_unit(concepts: list[Concept]) -> OrderedDict[str, list[Concept]]:
    """Syllabus order; learner requests last."""
    grouped: OrderedDict[str, list[Concept]] = OrderedDict()
    for concept in sorted(concepts, key=lambda c: c.origin is ConceptOrigin.LEARNER_REQUEST):
        grouped.setdefault(concept.unit, []).append(concept)
    return grouped
