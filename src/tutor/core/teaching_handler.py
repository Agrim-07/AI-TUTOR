"""Per-subject teaching conversation: pick a concept, teach a chunk, check understanding, record evidence.

All reads and writes go through the ACTIVE SubjectRef, so another subject's concepts or questions
can never appear here (P08).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from datetime import date, datetime, timedelta
from typing import Any

from tutor.analysis.deep_analysis import topic_key
from tutor.assessment import memory
from tutor.assessment.assessor import Assessor
from tutor.assessment.reply_intent import ReplyIntent, ReplyKind, classify_reply, looks_unrelated
from tutor.assessment.rubric import decide_verdict, mastery_score, quoted_verbatim
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.core import concept_matcher
from tutor.core.jobs import JobRunner
from tutor.core.plan_service import PlanService
from tutor.domain.models import (
    Attempt,
    CheckQuestion,
    Concept,
    ConceptOrigin,
    ConceptRubric,
    GradeResult,
    Lesson,
    LessonKind,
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
    LessonRepository,
    MasteryRepository,
    MisconceptionRepository,
    SubjectStateRepository,
    TraceRepository,
)
from tutor.teaching.claims import ClaimExtractor
from tutor.teaching.writer import Writer

logger = logging.getLogger(__name__)

PHASE_AWAIT_SYLLABUS = "await_syllabus"
PHASE_CHOOSE_TOPIC = "choose_topic"
PHASE_CONFIRM_EXTRA = "confirm_extra"
PHASE_AWAIT_ANSWER = "await_answer"

IDK_PHRASES = {"i don't know", "i dont know", "idk", "no idea", "not sure"}
# P03: claims of understanding are verified with a new question, never taken on trust.
KNOWN_PHRASES = {
    "i already know this",
    "already know",
    "i know this",
    "i know",
    "i understand",
    "i understood",
    "got it",
    "understood",
    "makes sense",
    "i get it",
    "ok got it",
}
GAP_PHRASES = {"explain the gap", "explain it another way", "re-teach", "reteach", "explain again"}
GAP_BUTTONS = ["Explain the gap", "next"]
RETENTION_CHECK_AFTER = timedelta(days=3)
NEXT_PHRASES = {"next", "next topic", "what next", "continue", "start", "go"}
TEACH_ANYWAY = "teach it anyway"
CHECK_BUTTONS = ["I don't know", "I already know this"]
PENDING_BUTTONS = [*CHECK_BUTTONS, "skip"]
PENDING_LEADS = {
    ReplyKind.HELP: (
        "You're on a check question. Answer it in your own words (any wording is fine), tap 'I don't know' "
        "to see the key ideas, or say 'skip' or 'teach me <topic>' to move on (not counted). "
        "'plan', 'map' and 'pdf' work any time."
    ),
    ReplyKind.CHATTER: "Take your time. Your check question is still open.",
    ReplyKind.QUESTION_BACK: (
        "That's a question for me rather than an answer, so I haven't graded it. "
        "Tap 'I don't know' to see the key ideas (and get them explained another way), "
        "or answer the check, or 'skip' to move on."
    ),
    ReplyKind.OFF_TOPIC: (
        "That doesn't look like an answer to the check question, so I haven't counted it. "
        "Answer in your own words, tap 'I don't know', or 'skip' to move on."
    ),
    ReplyKind.STALE: (
        "You sent that before you could see this question, so I haven't graded it or counted it. "
        "Please reply to the question below."
    ),
}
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
        lessons: LessonRepository,
        claims: ClaimExtractor,
        jobs: JobRunner,
        semantic: concept_matcher.SemanticMatcher,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._semantic = semantic
        self._lessons = lessons
        self._claims = claims
        self._jobs = jobs
        self._clock = clock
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
                question_id=state["question"]["question_id"],
            )
        return OutboundReply(f"Studying {ref.subject_code}. Type a topic, or 'next' for the next planned topic.")

    async def handle(
        self, ref: SubjectRef, profile: UserProfile, state: dict[str, Any], message: InboundMessage, today: date
    ) -> AsyncIterator[str | OutboundReply]:
        """Route one message by the subject's phase. Only a reply to the pending question is graded."""
        text = message.text.strip()
        phase = state.get("phase", PHASE_CHOOSE_TOPIC)
        if phase == PHASE_AWAIT_ANSWER:
            intent = classify_reply(text)
            acts_on_check = intent.kind is ReplyKind.ANSWER or (
                intent.kind is ReplyKind.MOVE_ON and intent.topic is None  # a bare "next" may be a double tap
            )
            if acts_on_check and not answers_pending_question(state, message):
                yield self._still_pending(ref, state, ReplyKind.STALE, text)
            elif intent.kind is ReplyKind.MOVE_ON:
                async for part in self._move_on(ref, profile, state, intent, today):
                    yield part
            elif intent.kind is ReplyKind.ANSWER:
                async for part in self._check_answer(ref, state, text):
                    yield part
            else:
                yield self._still_pending(ref, state, intent.kind, text)
        elif state.get("gap") and text.lower().strip(" .!") in GAP_PHRASES:
            async for part in self._reteach_gap(ref, profile, state):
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
        suggested = state.pop("suggestions", {})
        concept = self._concepts.get(ref, suggested[text]) if text in suggested else None
        if concept is None and text.lower() in NEXT_PHRASES:
            concept = self._next_planned(ref, profile, concepts, today)
        concept = concept or concept_matcher.match(text, self._untaught_first(ref, concepts))
        if concept is None:
            async for part in self._suggest(ref, state, text, concepts):
                yield part
            return
        async for part in self._teach(ref, profile, state, concept):
            yield part

    async def _suggest(
        self, ref: SubjectRef, state: dict[str, Any], text: str, concepts: list[Concept]
    ) -> AsyncIterator[OutboundReply]:
        """No word match: offer the semantically closest syllabus concepts for the learner to confirm."""
        in_scope = [c for c in concepts if c.origin is not ConceptOrigin.LEARNER_REQUEST]
        try:  # the semantic layer is the judge: an empty answer means "not in this syllabus"
            semantic = await self._semantic.suggest(ref.user_id, text, in_scope, self._untaught_first(ref, in_scope))
            options = {c.topic: c.concept_id for _, c in semantic}  # teaching starts at the first untaught concept
        except concept_matcher.SemanticUnavailableError:  # models down: partial word matches are the best we have
            options = {c.title: c.concept_id for _, c in concept_matcher.best_matches(text, in_scope)}
        state.update(phase=PHASE_CONFIRM_EXTRA, pending_topic=text[:120], suggestions=options)
        self._trace(ref, "matcher", "suggest", {"query": text[:120], "options": list(options)})
        if options:
            lead = (
                f"I couldn't find '{text[:80]}' word-for-word in your {ref.subject_code} syllabus. "
                "Did you mean one of these?"
            )
        else:
            lead = f"'{text[:80]}' doesn't seem to be in the {ref.subject_code} syllabus scope."
        yield OutboundReply(lead, buttons=[*options, "Teach it anyway"])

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
        state.clear()
        state.update(concept_id=concept.concept_id, title=label, base_chunk=chunk)
        async for part in self._ask(ref, state, chunk, LessonKind.TEACH, intro="Check your understanding: "):
            yield part

    async def _reteach_gap(
        self, ref: SubjectRef, profile: UserProfile, state: dict[str, Any]
    ) -> AsyncIterator[str | OutboundReply]:
        """P03: re-teach only the missing ideas, then check them with a new question."""
        gap = list(state.pop("gap"))
        parts: list[str] = []
        async for delta in self._writer.stream_gap(
            state["title"], profile, state.get("base_chunk", state["chunk"]), gap
        ):
            parts.append(delta)
            yield delta
        chunk = "".join(parts).strip()
        async for part in self._ask(ref, state, chunk, LessonKind.GAP, intro="Let's check just that part: "):
            yield part

    async def _ask(
        self,
        ref: SubjectRef,
        state: dict[str, Any],
        chunk: str,
        kind: LessonKind | None,
        *,
        intro: str,
        verify: bool = False,
    ) -> AsyncIterator[OutboundReply]:
        """Store the lesson, queue its claims, and ask a question never asked before on this concept."""
        concept_id = state["concept_id"]
        if kind is not None and chunk:  # verify questions reuse the existing lesson
            lesson_id = self._lessons.add(
                Lesson(ref, concept_id, kind, chunk, self._writer.model_id, created_at=self._clock())
            )
            self._trace(ref, "writer", "chunk", {"concept_id": concept_id, "kind": kind.value, "chars": len(chunk)})
            await self._jobs.submit(
                f"claims:{lesson_id}",
                lambda: self._claims.record(ref, concept_id, lesson_id, chunk, self._writer.model_id),
            )
        asked = self._asked(ref, state)
        question = await self._assessor.make_question(chunk, avoid=tuple(asked))
        self._trace(ref, "assessor", "question", asdict(question))
        state.update(
            phase=PHASE_AWAIT_ANSWER,
            chunk=chunk,
            question=asdict(question),
            asked=[*asked, question.prompt],
            asked_at=self._clock().isoformat(),
            verify=verify,
        )
        yield OutboundReply(
            f"{intro}{question.prompt}\n(Answer in your own words; any wording is fine.)",
            buttons=CHECK_BUTTONS,
            question_id=question.question_id,
        )

    def _asked(self, ref: SubjectRef, state: dict[str, Any]) -> list[str]:
        """Every question already asked on this concept, from history and this session."""
        history = [a.question for a in self._attempts.for_concept(ref, state["concept_id"])]
        return list(dict.fromkeys([*history, *state.get("asked", [])]))

    async def _move_on(
        self, ref: SubjectRef, profile: UserProfile, state: dict[str, Any], intent: ReplyIntent, today: date
    ) -> AsyncIterator[str | OutboundReply]:
        """Leave the pending check without grading or recording it, then do what was asked."""
        self._trace(ref, "intent", "move_on", {"concept_id": state.get("concept_id"), "topic": intent.topic})
        state.update(phase=PHASE_CHOOSE_TOPIC, verify=False)
        yield OutboundReply(f"Leaving the check on '{state.get('title', 'this topic')}' (not counted).")
        async for part in self._choose(ref, profile, state, intent.topic or "next", today):
            yield part

    def _still_pending(self, ref: SubjectRef, state: dict[str, Any], kind: ReplyKind, text: str) -> OutboundReply:
        """Not an answer: say so, nothing is recorded, and the same check stays open."""
        self._trace(ref, "intent", kind.value, {"concept_id": state.get("concept_id"), "chars": len(text)})
        prompt = state["question"]["prompt"]
        return OutboundReply(
            f"{PENDING_LEADS[kind]}\n\nCheck question: {prompt}",
            buttons=PENDING_BUTTONS,
            question_id=state["question"]["question_id"],
        )

    async def _check_answer(
        self, ref: SubjectRef, state: dict[str, Any], answer: str
    ) -> AsyncIterator[str | OutboundReply]:
        question = question_from_state(state["question"])
        concept_id = state["concept_id"]
        lowered = answer.lower().strip(" .!")
        if lowered in KNOWN_PHRASES:
            intro = "Great, let's confirm it with a different question, in your own words: "
            async for part in self._ask(ref, state, state["chunk"], None, intro=intro, verify=True):
                yield part
            return
        if lowered in IDK_PHRASES:
            ideas = "\n".join(f"- {i}" for i in question.rubric.required_ideas)
            self._record_attempt(ref, concept_id, question, answer, None, None)
            state.update(phase=PHASE_CHOOSE_TOPIC, gap=list(question.rubric.required_ideas))
            yield OutboundReply(
                f"No problem. The key ideas are:\n{ideas}\nWant me to explain them another way, or move on?",
                buttons=["Explain it another way", "next"],
            )
            return
        result = await self._assessor.grade(question, answer)
        context = (question.prompt, *question.rubric.required_ideas, state.get("chunk", ""))
        if not result.attempted and looks_unrelated(answer, *context):  # both must agree: see reply_intent
            yield self._still_pending(ref, state, ReplyKind.OFF_TOPIC, answer)
            return
        if result.misconception and not quoted_verbatim(result.misconception_evidence, answer):
            # Last line of defence: a stored misconception must quote THIS answer to THIS question.
            logger.error("dropped a misconception whose quote is not in the graded answer")
            result = decide_verdict(result.judgements, None)
        feedback = format_feedback(result)
        self._record_grade(ref, concept_id, question, answer, result, feedback)
        verified = state.get("verify")
        state.update(phase=PHASE_CHOOSE_TOPIC, verify=False)
        if result.verdict is Verdict.UNDERSTOOD:
            state.pop("gap", None)
            lead = "Confirmed: you do know this. " if verified else ""
            yield OutboundReply(lead + feedback + "\n\nType 'next' for the next planned topic, or name a topic.")
            return
        state["gap"] = list(result.missing_ideas) or list(question.rubric.required_ideas)
        yield OutboundReply(
            feedback + "\n\nI can re-teach just the missing part, or we can move on.", buttons=GAP_BUTTONS
        )

    def _mark_taught(self, ref: SubjectRef, concept_id: str) -> None:
        record = self._mastery.get(ref, concept_id) or MasteryRecord(ref, concept_id)
        if record.progress is ProgressStatus.NOT_STARTED:
            record.progress = ProgressStatus.TAUGHT
            record.updated_at = self._clock()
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
        """Store the attempt, update mastery and memory layer, and keep misconception records (P01)."""
        self._trace(ref, "assessor", "grade", {"question_id": question.question_id, **grade_trace(result)})
        reasoning_ok = result.misconception is None  # a right conclusion reached through an error is not understanding
        self._record_attempt(ref, concept_id, question, answer, result, reasoning_ok)
        now = self._clock()
        if result.verdict is Verdict.UNDERSTOOD:
            for record in self._misconceptions.for_subject(ref, unresolved_only=True):
                if record.concept_id == concept_id and record.record_id is not None:
                    self._misconceptions.resolve(ref, record.record_id, now, now + RETENTION_CHECK_AFTER)
            return
        missing = "; ".join(result.missing_ideas)
        self._misconceptions.add(
            MisconceptionRecord(
                ref,
                concept_id,
                answer,
                result.verdict,
                result.misconception or f"missing ideas: {missing}",
                feedback,
                created_at=now,
            )
        )

    def _record_attempt(
        self,
        ref: SubjectRef,
        concept_id: str,
        question: CheckQuestion,
        answer: str,
        result: GradeResult | None,
        reasoning_ok: bool | None,
    ) -> None:
        """Append the attempt, then recompute score and memory layer from the full history (P05)."""
        now = self._clock()
        verdict = result.verdict if result else None
        self._attempts.add(
            Attempt(
                ref,
                concept_id,
                question.prompt,
                answer,
                verdict,
                reasoning_ok,
                result.misconception if result else None,
                now,
                question.rubric.required_ideas,
            )
        )
        record = self._mastery.get(ref, concept_id) or MasteryRecord(ref, concept_id)
        new = mastery_score(result) if result else 0.0
        record.score = new if record.attempts == 0 else NEW_SCORE_WEIGHT * new + (1 - NEW_SCORE_WEIGHT) * record.score
        record.attempts += 1
        record.progress = ProgressStatus.PRACTISED
        record.updated_at = now
        decision = memory.assess(record.layer, record.layer_since, self._attempts.for_concept(ref, concept_id))
        if decision.changed:
            self._trace(
                ref,
                "memory",
                "layer_change",
                {
                    "concept_id": concept_id,
                    "from": record.layer.value,
                    "to": decision.layer.value,
                    "reason": decision.reason,
                },
            )
            record.layer_since = decision.independent_count
        record.layer, record.layer_reason = decision.layer, decision.reason
        self._mastery.upsert(record)

    def _trace(self, ref: SubjectRef, agent: str, step: str, payload: dict[str, Any]) -> None:
        self._traces.append(ref.user_id, agent, step, payload, subject_code=ref.subject_code)


def answers_pending_question(state: dict[str, Any], message: InboundMessage) -> bool:
    """True only if the message was written after the learner was shown the pending question.

    The channel's reply_to (which question was on screen) decides. Without it, e.g. just after a bot
    restart, the message must have arrived after the question was asked. Telegram times have whole
    seconds, so the question's time is rounded down. A question saved by an older version has no time.
    """
    if message.reply_to is not None:
        return message.reply_to == state["question"]["question_id"]
    asked_at = state.get("asked_at")
    if asked_at is None or message.received_at is None:
        return True
    return message.received_at >= datetime.fromisoformat(asked_at).replace(microsecond=0)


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
        "misconception_evidence": result.misconception_evidence,
    }
