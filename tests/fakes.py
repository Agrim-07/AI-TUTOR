"""Test doubles: a scripted LLM so no test ever calls a real model or the network."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from tutor.llm.base import ChatMessage, LLMProvider
from tutor.teaching.prompts import IDEA_SYSTEM


class ScriptedLLM(LLMProvider):
    """Returns queued responses in order and records every call.

    The grader's one-idea calls are answered from ``idea_checks`` (idea text -> JSON); by default the idea is
    not shown, so tests that are not about them need not script them.
    """

    def __init__(self, completions: list[str] | None = None, stream_text: str = "") -> None:
        self.completions = list(completions or [])
        self.stream_text = stream_text
        self.idea_checks: dict[str, str] = {}
        self.calls: list[tuple[str, str, list[ChatMessage]]] = []

    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        self.calls.append(("complete", model_id, list(messages)))
        if messages[0].content == IDEA_SYSTEM:
            idea = messages[-1].content.rpartition("\nIdea: ")[2]
            return self.idea_checks.get(idea, '{"evidence": null, "present": false}')
        return self.completions.pop(0)

    async def stream(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        self.calls.append(("stream", model_id, list(messages)))
        for word in self.stream_text.split(" "):
            yield word + " "

    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("embed", model_id, []))
        return [bag_of_words(t) for t in texts]


class RecordingJobRunner:
    """JobRunner double: records submitted jobs and runs them only when asked."""

    def __init__(self) -> None:
        self.jobs: list[tuple[str, object]] = []

    async def submit(self, name, job) -> None:
        self.jobs.append((name, job))

    async def run_all(self) -> None:
        jobs, self.jobs = self.jobs, []
        for _, job in jobs:
            await job()


EMBED_DIM = 64


def bag_of_words(text: str) -> list[float]:
    """Deterministic stand-in for an embedding: texts sharing words get similar vectors."""
    vector = [0.0] * EMBED_DIM
    for word in text.lower().replace(":", " ").split():
        if word not in {"search_query", "search_document", "the", "a", "of", "and", "an"}:
            vector[sum(map(ord, word)) % EMBED_DIM] += 1.0
    return vector
