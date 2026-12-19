"""TutorService: the channel-agnostic core. Input (user_id, message) -> streamed reply.

It knows nothing about HTTP or Telegram (SRP); channels depend on it via TutorPort (DIP).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from tutor.assessment.assessor import Assessor
from tutor.assessment.rubric import mastery_score
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.domain.models import (
    CheckQuestion,
    ConceptRubric,
    GradeResult,
    MasteryRecord,
    UserProfile,
    Verdict,
    utc_now,
)
from tutor.llm.base import LLMError
from tutor.llm.json_utils import ModelOutputError
from tutor.profile.flow import AnswerError, ProfileFlow
from tutor.repositories.base import (
    MasteryRepository,
    ProfileRepository,
    SessionStateRepository,
    TraceRepository,
)
from tutor.teaching.writer import Writer

logger = logging.getLogger(__name__)

PHASE_PROFILE = "profile"
PHASE_CHOOSE_TOPIC = "choose_topic"
PHASE_AWAIT_ANSWER = "await_answer"

IDK_PHRASES = {"i don't know", "i dont know", "idk", "no idea", "not sure"}
KNOWN_PHRASES = {"i already know this", "already know", "i know this", "skip"}
RESET_COMMANDS = {"/reset", "reset profile"}

WELCOME = (
    "Hi! I'm your winter-break study tutor. Let's make this break count before the next semester. "
    "A few quick questions first, so I only teach what matters to you."
)
SERVICE_ERROR = "Sorry, the local model didn't respond properly. Please try again in a moment."


class TutorService:
    """Orchestrates the profile interview, one teaching chunk and an understanding check."""

    def __init__(
        self,
        profiles: ProfileRepository,
        sessions: SessionStateRepository,
        mastery: MasteryRepository,
        traces: TraceRepository,
        profile_flow: ProfileFlow,
        writer: Writer,
        assessor: Assessor,
    ) -> None:
        self._profiles = profiles
        self._sessions = sessions
        self._mastery = mastery
        self._traces = traces
        self._flow = profile_flow
        self._writer = writer
        self._assessor = assessor

    async def handle(self, message: InboundMessage) -> AsyncIterator[str | OutboundReply]:
        """Process one user message and stream the reply."""
        state = self._sessions.load(message.user_id)
        profile = self._profiles.get(message.user_id) or UserProfile(user_id=message.user_id)
        text = message.text.strip()
        try:
            if text.lower() in RESET_COMMANDS:
                state, profile = {}, UserProfile(user_id=message.user_id)
                self._profiles.save(profile)
            async for part in self._dispatch(profile, state, text):
                yield part
        except (LLMError, ModelOutputError):
            logger.exception("model failure for user turn")
            yield OutboundReply(SERVICE_ERROR)
        finally:
            self._sessions.store(message.user_id, state)

    async def _dispatch(
        self, profile: UserProfile, state: dict[str, Any], text: str
    ) -> AsyncIterator[str | OutboundReply]:
        phase = state.get("phase")
        if phase is None:
            state.update(phase=PHASE_PROFILE, answered=[])
            yield OutboundReply(WELCOME)
            yield OutboundReply(self._flow.next_question(profile, set()).prompt)  # type: ignore[union-attr]
        elif not text:
            yield self._resume_prompt(profile, state)
        elif phase == PHASE_PROFILE:
            yield self._profile_step(profile, state, text)
        elif phase == PHASE_CHOOSE_TOPIC:
            async for part in self._teach(profile, state, text):
                yield part
        elif phase == PHASE_AWAIT_ANSWER:
            async for part in self._check_answer(profile, state, text):
                yield part

    def _resume_prompt(self, profile: UserProfile, state: dict[str, Any]) -> OutboundReply:
        """Re-show where the user left off (empty message = channel opened again)."""
        phase = state["phase"]
        if phase == PHASE_PROFILE:
            question = self._flow.next_question(profile, set(state.get("answered", [])))
            return OutboundReply("Welcome back! " + (question.prompt if question else ""))
        if phase == PHASE_AWAIT_ANSWER:
            return OutboundReply(
                f"Welcome back! We were on '{state['topic']}'. Your check question: {state['question']['prompt']}",
                buttons=["I don't know", "I already know this"],
            )
        return OutboundReply("Welcome back! Which topic shall we study now?")

    def _profile_step(self, profile: UserProfile, state: dict[str, Any], text: str) -> OutboundReply:
        answered = set(state.get("answered", []))
        try:
            nxt = self._flow.answer(profile, answered, text)
        except AnswerError as exc:
            return OutboundReply(str(exc))
        state["answered"] = sorted(answered)
        self._profiles.save(profile)
        if nxt is not None:
            return OutboundReply(nxt.prompt)
        state["phase"] = PHASE_CHOOSE_TOPIC
        scope = profile.target_subject_code or profile.exam
        return OutboundReply(f"Profile saved for {scope}. Which topic shall we start with? (e.g. 'stacks')")

    async def _teach(
        self, profile: UserProfile, state: dict[str, Any], topic: str
    ) -> AsyncIterator[str | OutboundReply]:
        if not topic:
            yield OutboundReply("Tell me a topic to start with.")
            return
        parts: list[str] = []
        async for delta in self._writer.stream_chunk(topic, profile):
            parts.append(delta)
            yield delta
        chunk = "".join(parts).strip()
        self._traces.append(profile.user_id, "writer", "chunk", {"topic": topic, "chars": len(chunk)})
        question = await self._assessor.make_question(chunk)
        self._traces.append(profile.user_id, "assessor", "question", asdict(question))
        state.update(phase=PHASE_AWAIT_ANSWER, topic=topic, chunk=chunk, question=asdict(question))
        yield OutboundReply(
            f"Check your understanding: {question.prompt}\n(Answer in your own words; any wording is fine.)",
            buttons=["I don't know", "I already know this"],
        )

    async def _check_answer(
        self, profile: UserProfile, state: dict[str, Any], answer: str
    ) -> AsyncIterator[str | OutboundReply]:
        question = _question_from_state(state["question"])
        lowered = answer.lower().strip(" .!")
        if lowered in KNOWN_PHRASES:
            state["phase"] = PHASE_CHOOSE_TOPIC
            yield OutboundReply("Noted, we'll move on. What topic next?")
            return
        if lowered in IDK_PHRASES:
            ideas = "\n".join(f"- {i}" for i in question.rubric.required_ideas)
            state["phase"] = PHASE_CHOOSE_TOPIC
            self._record_mastery(profile.user_id, state["topic"], 0.0)
            yield OutboundReply(f"No problem. The key ideas are:\n{ideas}\nWhat topic next?")
            return
        result = await self._assessor.grade(question, answer)
        self._traces.append(profile.user_id, "assessor", "grade", _grade_trace(result))
        self._record_mastery(profile.user_id, state["topic"], mastery_score(result))
        state["phase"] = PHASE_CHOOSE_TOPIC
        yield OutboundReply(format_feedback(result) + "\n\nWhat topic next?")

    def _record_mastery(self, user_id: str, topic: str, score: float) -> None:
        topic_id = topic.strip().lower()[:80]
        previous = {m.topic_id: m for m in self._mastery.for_user(user_id)}.get(topic_id)
        attempts = previous.attempts + 1 if previous else 1
        self._mastery.upsert(MasteryRecord(user_id, topic_id, score, attempts, utc_now()))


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


def _question_from_state(data: dict[str, Any]) -> CheckQuestion:
    rubric = data["rubric"]
    return CheckQuestion(
        question_id=data["question_id"],
        kind=data["kind"],
        prompt=data["prompt"],
        rubric=ConceptRubric(tuple(rubric["required_ideas"]), tuple(rubric["common_misconceptions"])),
        options=tuple(data.get("options", ())),
    )


def _grade_trace(result: GradeResult) -> dict[str, Any]:
    return {
        "verdict": result.verdict.value,
        "ideas": [{"idea": j.idea, "present": j.present, "evidence": j.evidence} for j in result.judgements],
        "misconception": result.misconception,
    }
