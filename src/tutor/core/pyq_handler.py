"""Chat commands for the PYQ review step and results (works on any channel: plain text plus buttons).

pyq / papers              status, and the questions still to review
edit 12: <text>           correct an extracted question
marks 12: 5               set marks (needed for marks-aware solutions)
delete 12                 drop a wrongly extracted line
map questions             confirm the reviewed list and map it to the active syllabus
not in syllabus           the review list of out-of-scope questions (never printed in the PYQ PDF)
include 12                count an out-of-scope question after all (under its closest topic)
solutions                 write marks-aware model answers in the background
"""

from __future__ import annotations

import re

from tutor.channels.base import OutboundReply
from tutor.core.concept_matcher import best_matches
from tutor.core.pyq_service import PaperIngest, PYQService
from tutor.domain.models import PYQMatch, PYQPaper, PYQuestion, SubjectRef

STATUS_COMMANDS = {"pyq", "pyqs", "papers", "questions", "question papers"}
CONFIRM_COMMANDS = {"map questions", "map these questions", "confirm questions", "map pyqs"}
NOT_IN_SYLLABUS_COMMANDS = {"not in syllabus", "out of syllabus", "not in this syllabus"}
SOLUTION_COMMANDS = {"solutions", "write solutions", "pyq solutions"}
EDIT = re.compile(r"^edit\s+#?(\d+)\s*[:\-]\s*(.+)$", re.IGNORECASE | re.DOTALL)
MARKS = re.compile(r"^marks\s+#?(\d+)\s*[:\-]?\s*(\d{1,3})$", re.IGNORECASE)
DELETE = re.compile(r"^delete\s+#?(\d+)$", re.IGNORECASE)
INCLUDE = re.compile(r"^include\s+#?(\d+)$", re.IGNORECASE)
CONFIRM_BUTTON = "Map these questions"
SOLUTIONS_BUTTON = "Write solutions"
LISTING_CHARS = 160
REVIEW_HELP = (
    "Fix anything wrong with 'edit 12: <text>', 'marks 12: 5' or 'delete 12'. "
    f"When the list looks right, press '{CONFIRM_BUTTON}'."
)


class PYQHandler:
    """Turns PYQ commands into replies; returns None for anything else (SRP: parsing and wording only)."""

    def __init__(self, service: PYQService) -> None:
        self._service = service

    def after_upload(self, ref: SubjectRef, result: PaperIngest) -> OutboundReply:
        """The review step: show what was extracted before anything is mapped."""
        paper = result.paper
        ocr = " It was read with OCR, so please check the wording closely." if paper.used_ocr else ""
        source = paper.tag if paper.tag != paper.filename else "no subject code or year found"
        head = (
            f"Question paper '{paper.filename}' ({source}): {len(result.questions)} questions found.{ocr} "
            f"Any subject code is fine: only the {ref.subject_code} syllabus decides what counts."
        )
        return OutboundReply(f"{head}\n{_listing(result.questions)}\n{REVIEW_HELP}", [CONFIRM_BUTTON])

    async def handle(self, ref: SubjectRef, text: str) -> OutboundReply | None:
        """Reply to a PYQ command, or None if the text is not one."""
        command = " ".join(text.lower().split())
        if command in STATUS_COMMANDS:
            return self._status(ref)
        if command in CONFIRM_COMMANDS or text.strip() == CONFIRM_BUTTON:
            count = await self._service.confirm(ref)
            if not count and not self._service.questions(ref):
                return OutboundReply("Upload a question paper first (📎). Any subject code works.")
            return OutboundReply(
                f"Mapping {count or 'the remaining'} question(s) to the {ref.subject_code} syllabus in the "
                "background. Near-identical questions from different years are grouped and counted. "
                "Type 'pyq' to see progress."
            )
        if command in NOT_IN_SYLLABUS_COMMANDS:
            return self._not_in_syllabus(ref)
        if command in SOLUTION_COMMANDS or text.strip() == SOLUTIONS_BUTTON:
            return await self._start_solutions(ref)
        return self._edit_command(ref, text.strip())

    def _edit_command(self, ref: SubjectRef, text: str) -> OutboundReply | None:
        if match := EDIT.match(text):
            changed = self._service.edit(ref, int(match.group(1)), match.group(2))
            return _done(changed, f"Updated #{match.group(1)}.", int(match.group(1)))
        if match := MARKS.match(text):
            changed = self._service.set_marks(ref, int(match.group(1)), int(match.group(2)))
            return _done(changed, f"#{match.group(1)} is now {match.group(2)} marks.", int(match.group(1)))
        if match := DELETE.match(text):
            deleted = self._service.delete(ref, int(match.group(1)))
            return OutboundReply(
                f"Deleted #{match.group(1)}." if deleted else f"There is no question #{match.group(1)}."
            )
        if match := INCLUDE.match(text):
            return self._include(ref, int(match.group(1)))
        return None

    def _status(self, ref: SubjectRef) -> OutboundReply:
        status = self._service.status(ref)
        if not status["papers"]:
            return OutboundReply(
                f"No question papers yet for {ref.subject_code}. Upload one with 📎 (PDF, photo or text, "
                "from any subject code); I'll keep only the questions that fall within this syllabus."
            )
        mapping = status["mapping"]
        progress = (
            f" Mapping: {mapping['status']} ({mapping.get('done', 0)}/{mapping.get('total', 0)})."
            if isinstance(mapping, dict) and mapping.get("status") not in ("none", None)
            else ""
        )
        lines = [
            f"{status['papers']} paper(s), {status['questions']} questions: {status['in_scope']} in the "
            f"{ref.subject_code} syllabus, {status['not_in_syllabus']} not in it, {status['pending']} not mapped "
            f"yet.{progress}"
        ]
        review = self._service.pending_review(ref)
        buttons: list[str] = []
        if review:
            lines += [f"{len(review)} question(s) wait for your review:", _listing(review), REVIEW_HELP]
            buttons.append(CONFIRM_BUTTON)
        if status["missing_marks"]:
            ids = ", ".join(f"#{q.question_id}" for q in self._service.missing_marks(ref)[:10])
            lines.append(f"Marks needed for solutions: {ids} (e.g. 'marks 12: 5').")
        if status["in_scope"]:
            lines.append(f"Solutions written: {status['solved']}. The PYQ and Solutions PDFs are in the side panel.")
            buttons.append(SOLUTIONS_BUTTON)
        if status["not_in_syllabus"]:
            buttons.append("not in syllabus")
        return OutboundReply("\n".join(lines), buttons)

    def _not_in_syllabus(self, ref: SubjectRef) -> OutboundReply:
        out = [q for q in self._service.questions(ref) if q.match is PYQMatch.NOT_IN_SYLLABUS]
        if not out:
            return OutboundReply("Nothing is marked 'not in this syllabus'.")
        papers = self._service.papers(ref)
        lines = [
            f"#{q.question_id} [{_tag(papers.get(q.paper_id))}] {_short(q.text)} ({q.reason or 'no reason given'})"
            for q in out
        ]
        return OutboundReply(
            "Kept out of the PYQ PDF (not in the "
            f"{ref.subject_code} syllabus):\n" + "\n".join(lines) + "\nIf one belongs, type 'include <number>'."
        )

    def _include(self, ref: SubjectRef, question_id: int) -> OutboundReply:
        question = next((q for q in self._service.questions(ref) if q.question_id == question_id), None)
        concepts = self._service.scope_concepts(ref)
        if question is None or not concepts:
            return OutboundReply(f"There is no question #{question_id}.")
        matches = best_matches(question.text, concepts, 1)
        concept = matches[0][1] if matches else concepts[0]
        self._service.include(ref, question_id, concept)
        return OutboundReply(f"#{question_id} now counts under '{concept.unit} > {concept.topic}'.")

    async def _start_solutions(self, ref: SubjectRef) -> OutboundReply:
        missing = self._service.missing_marks(ref)
        queued = await self._service.start_solutions(ref)
        ask = ""
        if missing:
            ids = ", ".join(f"#{q.question_id}" for q in missing[:10])
            ask = f" These have no marks, so I can't size their answers yet: {ids}. Reply e.g. 'marks 12: 5'."
        if not queued:
            return OutboundReply(("Every mapped question with marks already has a solution." + ask).strip())
        return OutboundReply(
            f"Writing {queued} marks-aware solution(s) in the background (AI-generated, verify before relying on "
            f"them). Type 'pyq' for progress; the Solutions PDF fills in as they finish.{ask}"
        )


def _listing(questions: list[PYQuestion]) -> str:
    return "\n".join(
        f"#{q.question_id} [{f'{q.marks} marks' if q.marks else 'marks?'}] {_short(q.text)}" for q in questions
    )


def _short(text: str) -> str:
    return text if len(text) <= LISTING_CHARS else text[: LISTING_CHARS - 1] + "…"


def _tag(paper: PYQPaper | None) -> str:
    return paper.tag if paper else "unknown paper"


def _done(changed: PYQuestion | None, message: str, question_id: int) -> OutboundReply:
    return OutboundReply(message if changed else f"There is no question #{question_id} (or the value is invalid).")
