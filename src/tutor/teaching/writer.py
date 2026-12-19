"""Writer: streams one teaching chunk in the model's own words."""

from __future__ import annotations

from collections.abc import AsyncIterator

from tutor.domain.models import UserProfile
from tutor.llm.base import ChatMessage, LLMProvider, Role
from tutor.llm.router import Job, ModelRouter
from tutor.teaching import prompts


def profile_summary(profile: UserProfile) -> str:
    """Compact, non-sensitive description of the learner for prompts."""
    parts = [
        profile.course or profile.exam or "learner",
        f"goal: {profile.goal}" if profile.goal else "",
        f"prior knowledge: {profile.prior_knowledge}" if profile.prior_knowledge else "",
        f"exam on {profile.deadline}" if profile.deadline else "",
    ]
    return "; ".join(p for p in parts if p)


class Writer:
    """Uses the 'teaching' model; output is streamed to the channel as it is generated."""

    def __init__(self, llm: LLMProvider, router: ModelRouter) -> None:
        self._llm = llm
        self._router = router

    def stream_chunk(self, topic: str, profile: UserProfile) -> AsyncIterator[str]:
        """Yield the text of one teaching chunk."""
        messages = [
            ChatMessage(Role.SYSTEM, prompts.WRITER_SYSTEM),
            ChatMessage(Role.USER, prompts.writer_prompt(topic, profile_summary(profile))),
        ]
        return self._llm.stream(self._router.model_for(Job.TEACHING), messages, temperature=0.4)
