"""TutorService: the channel-agnostic core. Input (user_id, message or upload) -> streamed reply.

It knows nothing about HTTP or Telegram (SRP); channels depend on it via TutorPort (DIP).
Responsibilities here: session handling, the profile interview, global commands and routing to the
active subject. Teaching lives in TeachingHandler; subjects in SubjectSetup; ingestion in SyllabusService.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from datetime import datetime
from typing import Any
from weakref import WeakValueDictionary

from tutor.channels.base import InboundMessage, OutboundReply
from tutor.core import session
from tutor.core.export_service import ExportedFile, ExportKind, ExportService
from tutor.core.knowledge_map import build_map, map_as_text
from tutor.core.plan_service import PlanService
from tutor.core.pyq_handler import PYQHandler
from tutor.core.pyq_service import PYQService
from tutor.core.subject_setup import SubjectSetup
from tutor.core.syllabus_service import IngestResult, SyllabusService
from tutor.core.teaching_handler import PHASE_AWAIT_SYLLABUS, PHASE_CHOOSE_TOPIC, TeachingHandler
from tutor.domain.models import SubjectKind, SubjectRef, UserProfile, UserSettings, utc_now
from tutor.guardrails.base import ALLOW, Guardrail
from tutor.ingestion.text_extract import ExtractionError
from tutor.llm.base import LLMError
from tutor.llm.json_utils import ModelOutputError
from tutor.profile.flow import AnswerError, ProfileFlow
from tutor.repositories.base import (
    ConceptRepository,
    MasteryRepository,
    ProfileRepository,
    SessionStateRepository,
    UserSettingsRepository,
)

logger = logging.getLogger(__name__)

USER_PHASE_PROFILE = "profile"
USER_PHASE_READY = "ready"
RESET_COMMANDS = {"/reset", "reset profile"}
PLAN_COMMANDS = {"plan", "/plan", "my plan", "study plan"}
MAP_COMMANDS = {"map", "/map", "progress", "knowledge map"}
SUBJECTS_COMMANDS = {"subjects", "/subjects", "my subjects"}
PDF_COMMANDS = {"pdf", "notes pdf", "/pdf", "q&a pdf", "qa pdf", "download notes", "export"}
SAMPLE_COMMANDS = {"sample", "use sample", "demo syllabus"}
SWITCH = re.compile(r"^(?:/subject|switch(?: to)?|study)\s+(.{2,40})$", re.IGNORECASE)
PLAN_PREVIEW_DAYS = 3

WELCOME = (
    "Hi! I'm your winter-break study tutor. Let's make this break count before the next semester. "
    "A few quick questions first, so I only teach what matters to you."
)
SERVICE_ERROR = "Sorry, the local model didn't respond properly. Please try again in a moment."
HELP = (
    "Commands: 'next' (next planned topic), a topic name, 'plan', 'map', 'pdf', 'pyq' (question papers), "
    "'subjects', 'switch to <code>'. Upload question papers from any subject code with 📎."
)


class TutorService:
    """Orchestrates sessions, the profile interview and routing to the active subject."""

    def __init__(
        self,
        profiles: ProfileRepository,
        sessions: SessionStateRepository,
        settings: UserSettingsRepository,
        concepts: ConceptRepository,
        mastery: MasteryRepository,
        profile_flow: ProfileFlow,
        subjects: SubjectSetup,
        syllabus: SyllabusService,
        plans: PlanService,
        teaching: TeachingHandler,
        exports: ExportService,
        pyqs: PYQHandler,
        pyq_service: PYQService,
        clock: Callable[[], datetime] = utc_now,
        guardrail: Guardrail | None = None,
    ) -> None:
        self._guardrail = guardrail
        self._exports = exports
        self._pyqs = pyqs
        self._pyq_service = pyq_service
        self._profiles = profiles
        self._sessions = sessions
        self._settings = settings
        self._concepts = concepts
        self._mastery = mastery
        self._flow = profile_flow
        self._subjects = subjects
        self._syllabus = syllabus
        self._plans = plans
        self._teaching = teaching
        self._clock = clock
        self._turns: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def _turn_lock(self, user_id: str) -> asyncio.Lock:
        """One turn at a time per user: overlapping turns would act on (and overwrite) the same state."""
        return self._turns.setdefault(user_id, asyncio.Lock())

    # ------------------------------------------------------------------ entry points

    async def handle(self, message: InboundMessage) -> AsyncIterator[str | OutboundReply]:
        """Process one user message and stream the reply. State is saved after every turn.

        A message that arrives while an earlier turn is running waits for it. It keeps its arrival time,
        so it can never be taken as the answer to a question that turn asks.
        """
        if message.received_at is None:
            message = replace(message, received_at=self._clock())
        async with self._turn_lock(message.user_id):
            async for part in self._turn(message):
                yield part

    async def _turn(self, message: InboundMessage) -> AsyncIterator[str | OutboundReply]:
        user_id = message.user_id
        state = self._sessions.load(user_id)
        profile = self._profiles.get(user_id) or UserProfile(user_id=user_id)
        settings = self._settings.get(user_id)
        new_session = session.touch(settings, self._clock())
        self._settings.save(settings)
        text = message.text.strip()
        decision = self._guardrail.check_input(user_id, text) if self._guardrail else ALLOW
        if not decision.allowed:  # Stage 9: nothing of this text is stored, graded or sent to a model
            logger.info("input guardrail fired: %s", decision.rule)
            yield OutboundReply(decision.reply)
            return
        try:
            if text.lower() in RESET_COMMANDS:
                state, profile = {}, UserProfile(user_id=user_id)  # subjects and their history are kept
                self._profiles.save(profile)
            async for part in self._dispatch(profile, state, settings, replace(message, text=text), new_session):
                yield self._checked(user_id, part)
        except (LLMError, ModelOutputError):
            logger.exception("model failure for user turn")
            yield OutboundReply(SERVICE_ERROR)
        finally:
            self._sessions.store(user_id, state)

    def _checked(self, user_id: str, part: str | OutboundReply) -> str | OutboundReply:
        """Output guardrail on complete replies (streamed deltas pass through; see guardrails/rules.py)."""
        if self._guardrail is None or not isinstance(part, OutboundReply):
            return part
        decision = self._guardrail.check_output(user_id, part.text)
        if decision.allowed:
            return part
        logger.warning("output guardrail fired: %s", decision.rule)
        return OutboundReply(decision.reply)

    async def upload(self, user_id: str, filename: str, data: bytes) -> AsyncIterator[str | OutboundReply]:
        """The syllabus first; once the subject has one, every upload is a question paper (PYQ)."""
        async with self._turn_lock(user_id):
            async for part in self._upload_turn(user_id, filename, data):
                yield part

    async def _upload_turn(self, user_id: str, filename: str, data: bytes) -> AsyncIterator[str | OutboundReply]:
        settings = self._settings.get(user_id)
        ref = settings.active_subject()
        if ref is None:
            yield OutboundReply("Please finish the quick profile first, so I know which subject code this is for.")
            return
        try:
            if self._subjects.has_scope(ref):
                yield OutboundReply("Reading the question paper…")
                yield self._pyqs.after_upload(ref, self._pyq_service.ingest(ref, filename, data))
                return
            result = await self._syllabus.ingest_upload(ref, filename, data)
        except ExtractionError as exc:
            yield OutboundReply(str(exc))
            return
        yield self._after_ingest(ref, result)

    def export(self, user_id: str, kind: ExportKind) -> ExportedFile | None:
        """Notes or Q&A PDF of the active subject (None before a subject exists)."""
        ref = self._settings.get(user_id).active_subject()
        return self._exports.export(ref, kind, self._clock()) if ref else None

    def subject_view(self, user_id: str) -> dict[str, Any]:
        """Knowledge map, plan and subject list for the active subject (web side panel)."""
        settings = self._settings.get(user_id)
        ref = settings.active_subject()
        subjects = [s.ref.subject_code for s in self._subjects.list_subjects(user_id)]
        if ref is None:
            return {"active": None, "subjects": subjects}
        profile = self._profiles.get(user_id) or UserProfile(user_id=user_id)
        knowledge = build_map(self._concepts.list(ref), self._mastery.for_subject(ref))
        plan = self._plans.build(ref, profile, session.local_today(settings, self._clock())).to_dict()
        return {
            "active": ref.subject_code,
            "subjects": subjects,
            "analysis": self._syllabus.analysis_status(ref),
            "map": knowledge,
            "plan": plan,
            "pyq": self._pyq_service.status(ref),
        }

    # ------------------------------------------------------------------ routing

    async def _dispatch(
        self,
        profile: UserProfile,
        state: dict[str, Any],
        settings: UserSettings,
        message: InboundMessage,
        new_session: bool,
    ) -> AsyncIterator[str | OutboundReply]:
        text = message.text
        phase = state.get("phase")
        if phase is None:
            state.update(phase=USER_PHASE_PROFILE, answered=[])
            yield OutboundReply(WELCOME)
            yield OutboundReply(self._flow.next_question(profile, set()).prompt)  # type: ignore[union-attr]
        elif phase == USER_PHASE_PROFILE:
            if not text:
                question = self._flow.next_question(profile, set(state.get("answered", [])))
                yield OutboundReply(WELCOME)  # no finished profile yet, so there is nothing to come "back" to
                yield OutboundReply(question.prompt if question else "")
            else:
                async for part in self._profile_step(profile, state, settings, text):
                    yield part
        else:
            async for part in self._ready(profile, settings, message, new_session):
                yield part

    async def _profile_step(
        self, profile: UserProfile, state: dict[str, Any], settings: UserSettings, text: str
    ) -> AsyncIterator[OutboundReply]:
        answered = set(state.get("answered", []))
        try:
            nxt = self._flow.answer(profile, answered, text)
        except AnswerError as exc:
            yield OutboundReply(str(exc))
            return
        state["answered"] = sorted(answered)
        self._profiles.save(profile)
        if nxt is not None:
            yield OutboundReply(nxt.prompt)
            return
        state["phase"] = USER_PHASE_READY
        subject = self._subjects.subject_for_profile(profile)
        self._subjects.activate(settings, subject)
        async for part in self._open_subject(subject.ref, subject.kind, profile):
            yield part

    async def _ready(
        self, profile: UserProfile, settings: UserSettings, message: InboundMessage, new_session: bool
    ) -> AsyncIterator[str | OutboundReply]:
        text = message.text
        ref = settings.active_subject()
        if ref is None:  # profile reset, or legacy user without a subject
            subject = self._subjects.subject_for_profile(profile)
            self._subjects.activate(settings, subject)
            ref = subject.ref
        command = text.lower()
        if match := SWITCH.match(text):
            async for part in self._switch(profile, settings, match.group(1)):
                yield part
            return
        if command in SUBJECTS_COMMANDS:
            codes = [s.ref.subject_code for s in self._subjects.list_subjects(profile.user_id)]
            yield OutboundReply("Your subjects: " + ", ".join(codes) + f". Active: {ref.subject_code}.")
            return
        if command in PLAN_COMMANDS:
            yield OutboundReply(self._plan_text(ref, profile, settings))
            return
        if command in PDF_COMMANDS:
            yield OutboundReply(
                f"Your {ref.subject_code} PDFs are ready in the side panel: Notes, Q&A, PYQ and Solutions. "
                "They include only this subject, and every model-written statement is labelled unverified "
                "until it is checked."
            )
            return
        if (pyq_reply := await self._pyqs.handle(ref, text)) is not None:
            yield pyq_reply
            return
        if command in MAP_COMMANDS:
            yield OutboundReply(map_as_text(build_map(self._concepts.list(ref), self._mastery.for_subject(ref))))
            return
        state = self._teaching.state(ref)
        try:
            async for part in self._subject_turn(ref, profile, settings, state, message, new_session):
                yield part
        finally:
            self._teaching.save_state(ref, state)

    async def _subject_turn(
        self,
        ref: SubjectRef,
        profile: UserProfile,
        settings: UserSettings,
        state: dict[str, Any],
        message: InboundMessage,
        new_session: bool,
    ) -> AsyncIterator[str | OutboundReply]:
        text = message.text
        if not self._subjects.has_scope(ref):
            async for part in self._await_syllabus(ref, state, text):
                yield part
            return
        if not text:
            prefix = "Welcome back! " if new_session else ""
            reply = self._teaching.resume_prompt(ref, state)
            yield OutboundReply(prefix + reply.text, reply.buttons, question_id=reply.question_id)
            return
        async for part in self._teaching.handle(
            ref, profile, state, message, session.local_today(settings, self._clock())
        ):
            yield part

    # ------------------------------------------------------------------ subjects

    async def _open_subject(
        self, ref: SubjectRef, kind: SubjectKind, profile: UserProfile
    ) -> AsyncIterator[OutboundReply]:
        """Greet a newly active subject: import exam scope, or ask for a syllabus."""
        if self._subjects.has_scope(ref):
            yield OutboundReply(f"Switched to {ref.subject_code}. Your history there is intact. " + HELP)
            return
        if kind is SubjectKind.EXAM and (syllabus := self._subjects.exam_syllabus(ref.subject_code)):
            result = await self._syllabus.ingest_parsed(ref, syllabus)
            yield self._after_ingest(ref, result)
            return
        state = self._teaching.state(ref)
        state["phase"] = PHASE_AWAIT_SYLLABUS
        self._teaching.save_state(ref, state)
        sample = (
            " Or type 'sample' to load the demo syllabus for this code."
            if self._subjects.sample_syllabus_text(ref.subject_code)
            else ""
        )
        yield OutboundReply(
            f"Profile saved for {ref.subject_code}. Please upload the official syllabus for {ref.subject_code} "
            f"(PDF or text) with the 📎 button.{sample}"
        )

    async def _await_syllabus(self, ref: SubjectRef, state: dict[str, Any], text: str) -> AsyncIterator[OutboundReply]:
        sample = self._subjects.sample_syllabus_text(ref.subject_code)
        if text.lower() in SAMPLE_COMMANDS and sample:
            result = await self._syllabus.ingest_upload(ref, "sample_syllabus.txt", sample.encode("utf-8"))
            state["phase"] = PHASE_CHOOSE_TOPIC
            yield self._after_ingest(ref, result)
            return
        hint = " (or type 'sample')" if sample else ""
        yield OutboundReply(f"I still need the syllabus for {ref.subject_code}: upload it with the 📎 button{hint}.")

    async def _switch(self, profile: UserProfile, settings: UserSettings, code: str) -> AsyncIterator[OutboundReply]:
        """Switch the active subject; registering a new code never touches other subjects."""
        subject = self._subjects.find_user_subject(profile.user_id, code)
        if subject is None:
            try:
                subject = self._subjects.subject_for_code(profile.user_id, code, profile.course or "")
            except ValueError:
                yield OutboundReply("That doesn't look like a subject code (e.g. 'switch to TCS 514').")
                return
        self._subjects.activate(settings, subject)
        async for part in self._open_subject(subject.ref, subject.kind, profile):
            yield part

    def _after_ingest(self, ref: SubjectRef, result: IngestResult) -> OutboundReply:
        units = "\n".join(f"• {u}" for u in result.units)
        books = ("\nReference books listed: " + "; ".join(result.references[:3])) if result.references else ""
        state = self._teaching.state(ref)
        state["phase"] = PHASE_CHOOSE_TOPIC
        self._teaching.save_state(ref, state)
        return OutboundReply(
            f"Got it: {result.concept_count} concepts across {len(result.units)} units for {ref.subject_code}:\n"
            f"{units}{books}\nI'm analysing depth, prerequisites and study time in the background; "
            "you can start right away. Type 'next' to begin with the first planned topic, or 'plan'.",
            buttons=["next", "plan", "map"],
        )

    def _plan_text(self, ref: SubjectRef, profile: UserProfile, settings: UserSettings) -> str:
        plan = self._plans.build(ref, profile, session.local_today(settings, self._clock()))
        lines = [*plan.notes]
        for day in plan.days[:PLAN_PREVIEW_DAYS]:
            items = ", ".join(
                f"{i.title} ({i.minutes}m{', ' + i.kind if i.kind != 'learn' else ''})" for i in day.items
            )
            lines.append(f"{day.day:%a %d %b}: {items}")
        if plan.skipped:
            lines.append("Skipped for time: " + ", ".join(plan.skipped[:8]))
        status = self._syllabus.analysis_status(ref)
        if status != "done":
            lines.append(f"(Deep analysis {status}; estimates will sharpen when it finishes.)")
        return "\n".join(lines)
