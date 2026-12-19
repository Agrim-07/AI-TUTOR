"""Run chat calls as Strands Agents (AWS open-source Strands Agents SDK) on Strands' OllamaModel.

LSP/DIP: this is just another LLMProvider. The router decides which jobs run here (``strands_jobs`` in
config/model_router.yaml) by giving their model ids a ``strands:`` prefix, and RoutingProvider dispatches
on that prefix. Tiers and providers therefore stay plain config. Each call builds a short-lived Agent:
our system prompt, the prior turns, then the final user message as the prompt. Tools are not used yet;
Stage 8 adds tool-using agents (Verifier, Researcher) on the same model setup.

Privacy and security:
- The model is always an explicit OllamaModel pointed at the local Ollama host. Strands' default model
  (Bedrock, via boto3) is never constructed, so no AWS credentials are read (a test enforces this).
- callback_handler=None: Strands would otherwise print streamed text to stdout.
- Telemetry: Strands exports traces only if StrandsTelemetry exporters are set up, which we never do.
- The request options (num_ctx, num_predict, keep_alive) match OllamaProvider, so Ollama never reloads a model when
  calls alternate between the direct path and Strands.
"""

from __future__ import annotations

import contextlib
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any

from tutor.llm.base import ChatMessage, LLMError, LLMProvider, Role
from tutor.llm.ollama_gate import ModelSwapGate
from tutor.llm.ollama_provider import DEFAULT_MAX_OUTPUT_TOKENS

logger = logging.getLogger(__name__)


def strands_available() -> bool:
    """True when the strands-agents package with its Ollama extra is importable."""
    try:
        import ollama  # noqa: F401
        import strands  # noqa: F401
    except ImportError:
        return False
    return True


class StrandsProvider(LLMProvider, ABC):
    """Template method: every Strands backend builds an Agent the same way; subclasses supply the model.

    OCP: a new Strands model provider (Bedrock, below in strands_bedrock_provider) is one subclass.
    """

    def _slot(self, model_id: str) -> AbstractAsyncContextManager[None]:
        """Admission control around one call (none by default)."""
        return contextlib.nullcontext()

    @abstractmethod
    def _model(self, model_id: str, temperature: float, json_mode: bool) -> Any:
        """Return a Strands Model instance for this call."""

    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        """Run one agent invocation and return its final text."""
        agent, prompt = self._agent(model_id, messages, temperature, json_mode)
        try:
            async with self._slot(model_id):
                result = await agent.invoke_async(prompt)
        except Exception as exc:  # boundary: Strands/SDKs raise many types; the core only knows LLMError
            raise LLMError(f"Strands agent call failed: {type(exc).__name__}") from exc
        return str(result).strip()

    async def stream(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        """Yield text deltas from the agent's event stream."""
        agent, prompt = self._agent(model_id, messages, temperature, json_mode=False)
        try:
            async with self._slot(model_id):
                async for event in agent.stream_async(prompt):
                    if "data" in event and isinstance(event["data"], str) and event["data"]:
                        yield event["data"]
        except Exception as exc:  # boundary, as above
            raise LLMError(f"Strands agent stream failed: {type(exc).__name__}") from exc

    def _agent(
        self, model_id: str, messages: Sequence[ChatMessage], temperature: float, json_mode: bool
    ) -> tuple[Any, str]:
        from strands import Agent

        system = "\n\n".join(m.content for m in messages if m.role is Role.SYSTEM) or None
        turns = [m for m in messages if m.role is not Role.SYSTEM]
        if not turns or turns[-1].role is not Role.USER:
            raise LLMError("a Strands agent call must end with a user message")
        agent = Agent(
            model=self._model(model_id, temperature, json_mode),
            system_prompt=system,
            messages=[{"role": m.role.value, "content": [{"text": m.content}]} for m in turns[:-1]],
            callback_handler=None,
            context_manager=False,  # no context reduction: our prompts are already sized for the model
        )
        return agent, turns[-1].content


class StrandsOllamaProvider(StrandsProvider):
    """Chat through Strands Agents; embeddings and warm-up delegate to the direct Ollama provider."""

    def __init__(
        self,
        host: str,
        context_tokens: int,
        keep_alive: str,
        embedder: LLMProvider,
        gate: ModelSwapGate | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        self._host = host
        self._max_output_tokens = max_output_tokens
        self._context_tokens = context_tokens
        self._keep_alive = keep_alive
        self._embedder = embedder
        self._gate = gate  # the same gate as the direct provider: they share one Ollama server

    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        """Strands has no embeddings API; use the direct Ollama provider."""
        return await self._embedder.embed(model_id, texts)

    async def warm_up(self, model_ids: Sequence[str]) -> None:
        """Preload through the direct provider (same options, so no reload later)."""
        await self._embedder.warm_up(model_ids)

    def _slot(self, model_id: str) -> AbstractAsyncContextManager[None]:
        return self._gate.use(model_id) if self._gate else contextlib.nullcontext()

    def _model(self, model_id: str, temperature: float, json_mode: bool) -> Any:
        from strands.models.ollama import OllamaModel

        return OllamaModel(
            self._host,
            model_id=model_id,
            temperature=temperature,
            keep_alive=self._keep_alive,
            options={"num_ctx": self._context_tokens, "num_predict": self._max_output_tokens},
            additional_args={"format": "json"} if json_mode else None,
        )
