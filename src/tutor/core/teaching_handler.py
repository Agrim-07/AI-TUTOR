"""Per-subject teaching conversation: pick a concept, teach a chunk, check understanding, record evidence.

All reads and writes go through the ACTIVE SubjectRef, so another subject's concepts or questions
can never appear here (P08).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from datetime import date
from typing import Any

from tutor.analysis.deep_analysis import topic_key
from tutor.assessment.assessor import Assessor
from tutor.assessment.rubric import mastery_score
from tutor.channels.base import OutboundReply
from tutor.core import concept_matcher
from tutor.core.plan_service import PlanService
from tutor.domain.models import (
    Attempt,
    CheckQuestion,
    Concept,
    ConceptOrigin,
    ConceptRubric,
    GradeResult,
    MasteryRecord,
    MisconceptionRecord,
    ProgressStatus,
    SubjectRef,
    UserProfile,
    Verdict,
    slugify,
    utc_now,
)
from tutor.repositories.base import (
    AttemptRepository,
    ConceptRepository,
    MasteryRepository,
    MisconceptionRepository,
    SubjectStateRepository,
    TraceRepository,
)
from tutor.teaching.writer import Writer

logger = logging.getLogger(__name__)

PHASE_AWAIT_SYLLABUS = "await_syllabus"
PHASE_CHOOSE_TOPIC = "choose_topic"
PHASE_CONFIRM_EXTRA = "confirm_extra"
PHASE_AWAIT_ANSWER = "await_answer"

IDK_PHRASES = {"i don't know", "i dont know", "idk", "no idea", "not sure"}
KNOWN_PHRASES = {"i already know this", "already know", "i know this", "skip"}
NEXT_PHRASES = {"next", "next topic", "what next", "continue", "start", "go"}
TEACH_ANYWAY = "teach it anyway"
CHECK_BUTTONS = ["I don't know", "I already know this"]
NEW_SCORE_WEIGHT = 0.6
EXTRA_UNIT = "Learner requests"


class TeachingHandler:
    """Handles one user turn inside the active subject."""

    def __init__(
        self,
        states: SubjectStateRepository,
        concepts: ConceptRepository,
        mastery: MasteryRepository,
        attempts: AttemptRepository,
        misconceptions: MisconceptionRepository,
        traces: TraceRepository,
        plans: PlanService,
        writer: Writer,
        assessor: Assessor,
    ) -> None:
        self._states = states
        self._concepts = concepts
        self._mastery = mastery
        self._attempts = attempts
        self._misconceptions = misconceptions
        self._traces = traces
        self._plans = plans
        self._writer = writer
        self._assessor = assessor

    def state(self, ref: SubjectRef) -> dict[str, Any]:
        """Saved teaching state of the subject."""
        return self._states.load(ref)

    def save_state(self, ref: SubjectRef, state: dict[str, Any]) -> None:
        """Persist teaching state (called after every turn: continuous saving)."""
        self._states.store(ref, state)

    def resume_prompt(self, ref: SubjectRef, state: dict[str, Any]) -> OutboundReply:
        """Where the learner left off in this subject."""
        if state.get("phase") == PHASE_AWAIT_ANSWER:
            return OutboundReply(
                f"We were on '{state['title']}' in {ref.subject_code}. "
                f"Your check question: {state['question']['prompt']}",
                buttons=CHECK_BUTTONS,
            )
        return OutboundReply(f"Studying {ref.subject_code}. Type a topic, or 'next' for the next planned topic.")

    async def handle(
        self, ref: SubjectRef, profile: UserProfile, state: dict[str, Any], text: str, today: date
    ) -> AsyncIterator[str | OutboundReply]:
        """Route one message by the subject's phase."""
        phase = state.get("phase", PHASE_CHOOSE_TOPIC)
        if phase == PHASE_AWAIT_ANSWER:
            async for part in self._check_answer(ref, state, text):
                yield part
        elif phase == PHASE_CONFIRM_EXTRA and text.lower().strip() == TEACH_ANYWAY:
            concept = self._extra_concept(ref, state.get("pending_topic", ""))
            async for part in self._teach(ref, profile, state, concept):
                yield part
        else:
            async for part in self._choose(ref, profile, state, text, today):
                yield part

    async def _choose(
        self, ref: SubjectRef, profile: UserProfile, state: dict[str, Any], text: str, today: date
    ) -> AsyncIterator[str | OutboundReply]:
        concepts = self._concepts.list(ref)
        concept = self._next_planned(ref, profile, concepts, today) if text.lower() in NEXT_PHRASES else None
        concept = concept or concept_matcher.match(text, self._untaught_first(ref, concepts))
        if concept is None:
            state.update(phase=PHASE_CONFIRM_EXTRA, pending_topic=text[:120])
            closest = [c.title for _, c in concept_matcher.best_matches(text, concepts)]
            yield OutboundReply(
                f"'{text[:80]}' isn't in the {ref.subject_code} syllabus scope."
                + (" Closest topics in your syllabus are below." if closest else ""),
                buttons=[*closest, "Teach it anyway"],
            )
            return
        async for part in self._teach(ref, profile, state, concept):
            yield part

    def _untaught_first(self, ref: SubjectRef, concepts: list[Concept]) -> list[Concept]:
        """Among equally good matches, prefer concepts not yet taught."""
        taught = {m.concept_id for m in self._mastery.for_subject(ref) if m.progress is not ProgressStatus.NOT_STARTED}
        return [c for c in concepts if c.concept_id not in taught] + [c for c in concepts if c.concept_id in taught]

    def _next_planned(
        self, ref: SubjectRef, profile: UserProfile, concepts: list[Concept], today: date
    ) -> Concept | None:
        planned = self._plans.next_topic(ref, profile, today)
        if planned is None:
            return None
        taught = {m.concept_id for m in self._mastery.for_subject(ref) if m.progress is not ProgressStatus.NOT_STARTED}
        key, _ = planned
        return next((c for c in concepts if topic_key(c) == key and c.concept_id not in taught), None)

    def _extra_concept(self, ref: SubjectRef, topic: str) -> Concept:
        """A learner-requested concept outside the syllabus (excluded from scope, plans and PDFs)."""
        concept = Concept(f"extra/{slugify(topic)}", EXTRA_UNIT, topic, origin=ConceptOrigin.LEARNER_REQUEST)
        self._concepts.upsert_many(ref, [concept])
        return concept

    async def _teach(
        self, ref: SubjectRef, profile: UserProfile, state: dict[str, Any], concept: Concept
    ) -> AsyncIterator[str | OutboundReply]:
        label = f"{concept.topic}: {concept.subtopic}" if concept.subtopic else concept.topic
        yield OutboundReply(f"📘 {ref.subject_code} › {concept.unit} › {label}")  # noqa: RUF001 - breadcrumb glyph
        parts: list[str] = []
        async for delta in self._writer.stream_chunk(f"{concept.unit} > {label}", profile):
            parts.append(delta)
            yield delta
        chunk = "".join(parts).strip()
        self._mark_taught(ref, concept.concept_id)
        self._trace(ref, "writer", "chunk", {"concept_id": concept.concept_id, "chars": len(chunk)})
        question = await self._assessor.make_question(chunk)
        self._trace(ref, "assessor", "question", asdict(question))
        state.clear()
        state.update(
            phase=PHASE_AWAIT_ANSWER, concept_id=concept.concept_id, title=label, chunk=chunk, question=asdict(question)
        )
        yield OutboundReply(
            f"Check your understanding: {question.prompt}\n(Answer in your own words; any wording is fine.)",
            buttons=CHECK_BUTTONS,
        )

    async def _check_answer(
        self, ref: SubjectRef, state: dict[str, Any], answer: str
    ) -> AsyncIterator[str | OutboundReply]:
        question = question_from_state(state["question"])
        concept_id = state["concept_id"]
        lowered = answer.lower().strip(" .!")
        if lowered in KNOWN_PHRASES:
            state.update(phase=PHASE_CHOOSE_TOPIC)
            yield OutboundReply("Noted. Type a topic, or 'next' for the next planned topic.")
            return
        if lowered in IDK_PHRASES:
            ideas = "\n".join(f"- {i}" for i in question.rubric.required_ideas)
            self._attempts.add(Attempt(ref, concept_id, question.prompt, answer, None))
            state.update(phase=PHASE_CHOOSE_TOPIC)
            yield OutboundReply(f"No problem. The key ideas are:\n{ideas}\nType 'next' to continue.")
            return
        result = await self._assessor.grade(question, answer)
        feedback = format_feedback(result)
        self._record_grade(ref, concept_id, question, answer, result, feedback)
        state.update(phase=PHASE_CHOOSE_TOPIC)
        yield OutboundReply(feedback + "\n\nType 'next' for the next planned topic, or name a topic.")

    def _mark_taught(self, ref: SubjectRef, concept_id: str) -> None:
        record = self._mastery.get(ref, concept_id) or MasteryRecord(ref, concept_id)
        if record.progress is ProgressStatus.NOT_STARTED:
            record.progress = ProgressStatus.TAUGHT
            record.updated_at = utc_now()
            self._mastery.upsert(record)

    def _record_grade(
        self,
        ref: SubjectRef,
        concept_id: str,
        question: CheckQuestion,
        answer: str,
        result: GradeResult,
        feedback: str,
    ) -> None:
        """Store the attempt, update mastery, and keep a misconception record for wrong/partial answers (P01)."""
        self._attempts.add(
            Attempt(ref, concept_id, question.prompt, answer, result.verdict, None, result.misconception)
        )
        record = self._mastery.get(ref, concept_id) or MasteryRecord(ref, concept_id)
        new = mastery_score(result)
        record.score = new if record.attempts == 0 else NEW_SCORE_WEIGHT * new + (1 - NEW_SCORE_WEIGHT) * record.score
        record.attempts += 1
        record.progress = ProgressStatus.PRACTISED
        record.updated_at = utc_now()
        self._mastery.upsert(record)
        if result.verdict is not Verdict.UNDERSTOOD:
            missing = "; ".join(result.missing_ideas)
            self._misconceptions.add(
                MisconceptionRecord(
                    ref,
                    concept_id,
                    answer,
                    result.verdict,
                    result.misconception or f"missing ideas: {missing}",
                    feedback,
                )
            )
        self._trace(ref, "assessor", "grade", grade_trace(result))

    def _trace(self, ref: SubjectRef, agent: str, step: str, payload: dict[str, Any]) -> None:
        self._traces.append(ref.user_id, agent, step, payload, subject_code=ref.subject_code)


def format_feedback(result: GradeResult) -> str:
    """Human-readable verdict with quoted evidence and missing ideas."""
    lines = [f"Verdict: {result.verdict.value}."]
    for judgement in result.judgements:
        if judgement.present:
            lines.append(f'✓ {judgement.idea} — you said: "{judgement.evidence}"')
    if result.missing_ideas:
        label = "Not yet shown" if result.verdict is Verdict.PARTLY else "Key ideas to revisit"
        lines.append(label + ":\n" + "\n".join(f"- {idea}" for idea in result.missing_ideas))
    if result.misconception:
        lines.append(f"Misconception to fix: {result.misconception}")
    return "\n".join(lines)


def question_from_state(data: dict[str, Any]) -> CheckQuestion:
    """Rebuild a CheckQuestion saved in session state."""
    rubric = data["rubric"]
    return CheckQuestion(
        question_id=data["question_id"],
        kind=data["kind"],
        prompt=data["prompt"],
        rubric=ConceptRubric(tuple(rubric["required_ideas"]), tuple(rubric["common_misconceptions"])),
        options=tuple(data.get("options", ())),
    )


def grade_trace(result: GradeResult) -> dict[str, Any]:
    """Trace payload for a grading step."""
    return {
        "verdict": result.verdict.value,
        "ideas": [{"idea": j.idea, "present": j.present, "evidence": j.evidence} for j in result.judgements],
        "misconception": result.misconception,
    }
