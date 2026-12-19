"""Model-layer abstraction: every agent talks to an LLMProvider, never to Ollama/Bedrock directly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    """Chat message role."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class ChatMessage:
    """One chat turn sent to a model."""

    role: Role
    content: str


class LLMError(RuntimeError):
    """Raised when a provider cannot produce a completion."""


class LLMProvider(ABC):
    """Text generation + embeddings behind one interface.

    DIP: the tutor core depends on this abstraction; OllamaProvider and
    BedrockProvider are interchangeable details (LSP) selected by config.
    """

    @abstractmethod
    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        """Return the full completion text; ``json_mode`` asks the model for a single JSON object."""

    @abstractmethod
    def stream(self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2) -> AsyncIterator[str]:
        """Yield completion text deltas as they arrive."""

    @abstractmethod
    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""

    async def warm_up(self, model_ids: Sequence[str]) -> None:  # noqa: B027 - optional hook, no-op by default
        """Preload models so the first user turn is fast. Providers without a load step keep this no-op."""
