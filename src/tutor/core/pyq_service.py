"""PYQ use case: upload -> review -> de-duplicate -> map to the TARGET subject -> frequency -> solutions.

Everything is scoped to the active subject (P08): papers from any subject code are stored under the
target subject, and only its syllabus decides what is in scope. Mapping and solutions run as background
jobs, so the chat never waits on the strong model.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from tutor.analysis.deep_analysis import topic_key
from tutor.core.jobs import JobRunner
from tutor.domain.models import (
    Concept,
    ConceptOrigin,
    Lesson,
    LessonKind,
    PYQMatch,
    PYQPaper,
    PYQSolution,
    PYQStatus,
    PYQuestion,
    SubjectRef,
)
from tutor.ingestion.text_extract import SUPPORTED_SUFFIXES, ExtractionError, extract
from tutor.llm.base import LLMError
from tutor.pyq.dedup import group_duplicates
from tutor.pyq.mapper import MappingUnavailableError, PYQMapper
from tutor.pyq.ocr import OcrEngine
from tutor.pyq.solutions import SolutionWriter
from tutor.pyq.splitter import split_paper
from tutor.repositories.base import (
    ArtifactRepository,
    ConceptRepository,
    DocumentRepository,
    LessonRepository,
    PYQRepository,
)
from tutor.storage.base import BlobStorage, safe_filename
from tutor.teaching.claims import ClaimExtractor

logger = logging.getLogger(__name__)

PYQ_DOCUMENT_KIND = "pyq"
MAPPING_KIND = "pyq_mapping"
SOLUTIONS_KIND = "pyq_solutions"
MAX_QUESTIONS_PER_PAPER = 120


@dataclass(frozen=True)
class PaperIngest:
    """Result of one upload, shown to the learner for review."""

    paper: PYQPaper
    questions: list[PYQuestion]


class PYQService:
    """Coordinates the PYQ pipeline for one subject at a time (DIP: every dependency is an abstraction)."""

    def __init__(
        self,
        pyqs: PYQRepository,
        concepts: ConceptRepository,
        documents: DocumentRepository,
        artifacts: ArtifactRepository,
        lessons: LessonRepository,
        storage: BlobStorage,
        mapper: PYQMapper,
        solutions: SolutionWriter,
        claims: ClaimExtractor,
        jobs: JobRunner,
        ocr: OcrEngine | None,
        max_bytes: int,
    ) -> None:
        self._pyqs = pyqs
        self._concepts = concepts
        self._documents = documents
        self._artifacts = artifacts
        self._lessons = lessons
        self._storage = storage
        self._mapper = mapper
        self._solutions = solutions
        self._claims = claims
        self._jobs = jobs
        self._ocr = ocr
        self._max_bytes = max_bytes
        self._locks: dict[SubjectRef, asyncio.Lock] = defaultdict(asyncio.Lock)

    # ------------------------------------------------------------------ upload and review

    def ingest(self, ref: SubjectRef, filename: str, data: bytes) -> PaperIngest:
        """Extract (OCR for scans and photos), split and store a paper; questions await review."""
        name = safe_filename(filename)
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ExtractionError("Please upload the question paper as PDF, image (PNG/JPG) or text.")
        if len(data) > self._max_bytes:
            raise ExtractionError(f"File too large (max {self._max_bytes // (1024 * 1024)} MB).")
        extracted = extract(name, data, self._ocr)
        metadata, raw = split_paper("\n".join(extracted.pages))
        if not raw:
            raise ExtractionError(
                "I couldn't find numbered questions in this file (like 'Q1.' or '1.'). "
                "Is it a question paper? A text PDF or a sharper photo usually helps."
            )
        digest = hashlib.sha256(data).hexdigest()
        folder = hashlib.sha256(f"{ref.subject_code}|{ref.scope}".encode()).hexdigest()[:16]
        key = self._storage.put(ref.user_id, f"{folder}/pyq/{digest[:12]}-{name}", data)
        self._documents.add(ref, PYQ_DOCUMENT_KIND, name, key, digest)
        paper = PYQPaper(ref, name, metadata.source_code, metadata.exam, metadata.year, extracted.used_ocr)
        questions = [PYQuestion(ref, 0, q.number, q.text, q.marks) for q in raw[:MAX_QUESTIONS_PER_PAPER]]
        paper_id = self._pyqs.add_paper(paper, questions)
        stored = [q for q in self._pyqs.questions(ref) if q.paper_id == paper_id]
        return PaperIngest(replace(paper, paper_id=paper_id), stored)

    def pending_review(self, ref: SubjectRef) -> list[PYQuestion]:
        """Questions extracted but not yet confirmed by the learner."""
        return [q for q in self._pyqs.questions(ref) if q.status is PYQStatus.EXTRACTED]

    def edit(self, ref: SubjectRef, question_id: int, text: str) -> PYQuestion | None:
        """Correct a question's text; its mapping is redone."""
        question = self._get(ref, question_id)
        if question is None or not text.strip():
            return None
        changed = replace(question, text=text.strip(), match=PYQMatch.PENDING, concept_id=None, reason="")
        self._pyqs.update(changed)
        return changed

    def set_marks(self, ref: SubjectRef, question_id: int, marks: int) -> PYQuestion | None:
        """Set or correct marks (needed for marks-aware solutions)."""
        question = self._get(ref, question_id)
        if question is None or not 1 <= marks <= 100:
            return None
        changed = replace(question, marks=marks)
        self._pyqs.update(changed)
        return changed

    def delete(self, ref: SubjectRef, question_id: int) -> bool:
        """Remove a wrongly extracted question."""
        return self._pyqs.delete_question(ref, question_id)

    def include(self, ref: SubjectRef, question_id: int, concept: Concept) -> PYQuestion | None:
        """Learner override: count a 'not in syllabus' question under a topic they chose."""
        question = self._get(ref, question_id)
        if question is None:
            return None
        changed = replace(
            question, match=PYQMatch.IN_SCOPE, concept_id=concept.concept_id, reason="added by you during review"
        )
        self._pyqs.update(changed)
        return changed

    async def confirm(self, ref: SubjectRef) -> int:
        """Confirm every reviewed question and start mapping in the background; return how many."""
        pending = self.pending_review(ref)
        for question in pending:
            self._pyqs.update(replace(question, status=PYQStatus.CONFIRMED))
        if pending or self._unmapped(ref):
            self._artifacts.save(ref, MAPPING_KIND, {"status": "queued"})
            await self._jobs.submit(f"pyq-map:{ref.subject_code}", lambda: self.run_mapping(ref))
        return len(pending)

    # ------------------------------------------------------------------ mapping job

    async def run_mapping(self, ref: SubjectRef) -> None:
        """De-duplicate, then map one question per group; duplicates inherit the decision (fewer model calls)."""
        async with self._locks[ref]:
            concepts = self.scope_concepts(ref)
            by_id = {c.concept_id: c for c in concepts}
            questions = [q for q in self._pyqs.questions(ref) if q.status is PYQStatus.CONFIRMED]
            groups = group_duplicates([(q.question_id or 0, q.text) for q in questions])
            members: dict[int, list[PYQuestion]] = defaultdict(list)
            for question in questions:
                members[groups[question.question_id or 0]].append(question)
            todo = [g for g, qs in members.items() if any(q.match is PYQMatch.PENDING for q in qs)]
            done = 0
            self._artifacts.save(ref, MAPPING_KIND, {"status": "running", "done": 0, "total": len(todo)})
            for group_id, group in members.items():
                decided = next((q for q in group if q.match is not PYQMatch.PENDING), None)
                if group_id in todo and decided is None:
                    try:
                        decision = await self._mapper.map(ref.user_id, group[0].text, concepts)
                    except MappingUnavailableError as exc:  # remaining groups stay pending; 'map' retries
                        logger.warning("PYQ mapping stopped: %s", exc)
                        self._artifacts.save(ref, MAPPING_KIND, {"status": "failed", "done": done, "total": len(todo)})
                        return
                    match = PYQMatch.IN_SCOPE if decision.in_scope else PYQMatch.NOT_IN_SYLLABUS
                    concept_id = decision.concept.concept_id if decision.concept else None
                    reason = decision.reason
                elif decided is not None:  # already mapped, or a new duplicate of a mapped question
                    match, concept_id, reason = decided.match, decided.concept_id, decided.reason
                else:
                    continue
                if concept_id is not None and concept_id not in by_id:  # syllabus changed since
                    match, concept_id = PYQMatch.PENDING, None
                for question in group:
                    self._pyqs.update(
                        replace(question, match=match, concept_id=concept_id, reason=reason, group_id=group_id)
                    )
                done += group_id in todo
                self._artifacts.save(ref, MAPPING_KIND, {"status": "running", "done": done, "total": len(todo)})
            self._artifacts.save(ref, MAPPING_KIND, {"status": "done", "done": done, "total": len(todo)})

    # ------------------------------------------------------------------ results

    def scope_concepts(self, ref: SubjectRef) -> list[Concept]:
        """Official + taught-in-class concepts (learner requests are not syllabus scope)."""
        return [c for c in self._concepts.list(ref) if c.origin is not ConceptOrigin.LEARNER_REQUEST]

    def questions(self, ref: SubjectRef) -> list[PYQuestion]:
        """All questions of the subject."""
        return self._pyqs.questions(ref)

    def papers(self, ref: SubjectRef) -> dict[int, PYQPaper]:
        """Papers by id (for source tags)."""
        return {p.paper_id or 0: p for p in self._pyqs.papers(ref)}

    def frequency(self, ref: SubjectRef) -> dict[str, int]:
        """In-scope occurrences per topic key, repeats across years included (feeds the planner's weightage)."""
        concepts = {c.concept_id: c for c in self._concepts.list(ref)}
        counts: Counter[str] = Counter()
        for question in self._pyqs.questions(ref):
            if question.match is PYQMatch.IN_SCOPE and question.concept_id in concepts:
                counts[topic_key(concepts[question.concept_id])] += 1
        return dict(counts)

    def status(self, ref: SubjectRef) -> dict[str, object]:
        """Counts and job states for the side panel and the 'pyq' command."""
        questions = self._pyqs.questions(ref)
        by_match = Counter(q.match for q in questions)
        mapping = self._artifacts.get(ref, MAPPING_KIND) or {"status": "none"}
        solutions = self._artifacts.get(ref, SOLUTIONS_KIND) or {"status": "none"}
        return {
            "papers": len(self._pyqs.papers(ref)),
            "questions": len(questions),
            "to_review": sum(q.status is PYQStatus.EXTRACTED for q in questions),
            "in_scope": by_match[PYQMatch.IN_SCOPE],
            "not_in_syllabus": by_match[PYQMatch.NOT_IN_SYLLABUS],
            "pending": by_match[PYQMatch.PENDING],
            "missing_marks": len(self.missing_marks(ref)),
            "mapping": mapping,
            "solutions": solutions,
            "solved": len(self._pyqs.solutions(ref)),
        }

    def missing_marks(self, ref: SubjectRef) -> list[PYQuestion]:
        """In-scope questions that need marks before a solution can be written (the spec says: ask)."""
        return [q for q in self._pyqs.questions(ref) if q.match is PYQMatch.IN_SCOPE and q.marks is None]

    def solutions(self, ref: SubjectRef) -> dict[tuple[int, int], PYQSolution]:
        """Written solutions by (group, marks)."""
        return self._pyqs.solutions(ref)

    # ------------------------------------------------------------------ solutions job

    async def start_solutions(self, ref: SubjectRef) -> int:
        """Queue solutions for every in-scope (group, marks) still unsolved; return how many."""
        todo = self._solution_todo(ref)
        if todo:
            self._artifacts.save(ref, SOLUTIONS_KIND, {"status": "queued", "done": 0, "total": len(todo)})
            await self._jobs.submit(f"pyq-solve:{ref.subject_code}", lambda: self.run_solutions(ref))
        return len(todo)

    async def run_solutions(self, ref: SubjectRef) -> None:
        """Write one marks-aware answer per (group, marks); queue its claims for the Verifier."""
        async with self._locks[ref]:
            todo = self._solution_todo(ref)
            concepts = {c.concept_id: c for c in self._concepts.list(ref)}
            for done, question in enumerate(todo):
                self._artifacts.save(ref, SOLUTIONS_KIND, {"status": "running", "done": done, "total": len(todo)})
                concept = concepts.get(question.concept_id or "")
                if concept is None or question.marks is None:
                    continue
                try:
                    content = await self._solutions.write(question.text, question.marks, concept.topic)
                except LLMError as exc:
                    logger.warning("solution writing stopped: %s", exc)
                    self._artifacts.save(ref, SOLUTIONS_KIND, {"status": "failed", "done": done, "total": len(todo)})
                    return
                model = self._solutions.model_id
                group = question.group_id or question.question_id or 0
                self._pyqs.save_solution(PYQSolution(ref, group, question.marks, content, model))
                lesson_id = self._lessons.add(Lesson(ref, concept.concept_id, LessonKind.SOLUTION, content, model))
                await self._jobs.submit(
                    f"claims:{lesson_id}",
                    lambda c=concept.concept_id, lid=lesson_id, text=content, m=model: self._claims.record(
                        ref, c, lid, text, m
                    ),
                )
            self._artifacts.save(ref, SOLUTIONS_KIND, {"status": "done", "done": len(todo), "total": len(todo)})

    def _solution_todo(self, ref: SubjectRef) -> list[PYQuestion]:
        solved = set(self._pyqs.solutions(ref))
        seen: set[tuple[int, int]] = set()
        todo = []
        for question in self._pyqs.questions(ref):
            if question.match is not PYQMatch.IN_SCOPE or question.marks is None:
                continue
            key = (question.group_id or question.question_id or 0, question.marks)
            if key not in solved and key not in seen:
                seen.add(key)
                todo.append(question)
        return todo

    def _unmapped(self, ref: SubjectRef) -> bool:
        return any(q.status is PYQStatus.CONFIRMED and q.match is PYQMatch.PENDING for q in self._pyqs.questions(ref))

    def _get(self, ref: SubjectRef, question_id: int) -> PYQuestion | None:
        return next((q for q in self._pyqs.questions(ref) if q.question_id == question_id), None)
