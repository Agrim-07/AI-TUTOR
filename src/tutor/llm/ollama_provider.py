"""OllamaProvider: talks to a local Ollama server over its HTTP API."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager

import httpx

from tutor.llm.base import ChatMessage, LLMError, LLMProvider
from tutor.llm.ollama_gate import ModelSwapGate, Unload

logger = logging.getLogger(__name__)


# A safety valve, far above any real reply here. Without it, JSON mode can make a small model emit
# whitespace after the closing brace until the whole context is full (minutes per call on a 4 GB GPU).
DEFAULT_MAX_OUTPUT_TOKENS = 2048


class OllamaProvider(LLMProvider):
    """LLMProvider backed by Ollama's /api/chat and /api/embed endpoints.

    DIP: the HTTP client is injected so tests can pass an httpx.MockTransport.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        context_tokens: int,
        keep_alive: str = "30m",
        gate: ModelSwapGate | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        self._client = client
        self._context_tokens = context_tokens
        self._max_output_tokens = max_output_tokens
        self._keep_alive = keep_alive
        self._gate = gate  # shared with the Strands provider: one resident chat model at a time

    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        """Return the full completion text (non-streaming request)."""
        payload = self._chat_payload(model_id, messages, temperature, stream=False)
        if json_mode:
            payload["format"] = "json"
        async with self._slot(model_id):
            response = await self._post("/api/chat", payload)
        return response.json().get("message", {}).get("content", "")

    async def stream(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        """Yield content deltas from Ollama's newline-delimited JSON stream."""
        payload = self._chat_payload(model_id, messages, temperature, stream=True)
        try:
            async with self._slot(model_id), self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    delta = _delta_from_line(line)
                    if delta:
                        yield delta
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama stream failed for model {model_id}: {exc}") from exc

    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        """Return embeddings for each text."""
        response = await self._post("/api/embed", {"model": model_id, "input": list(texts)})
        return response.json()["embeddings"]

    async def warm_up(self, model_ids: Sequence[str]) -> None:
        """Load each model into memory (an empty chat request loads without generating)."""
        for model_id in dict.fromkeys(model_ids):
            try:
                # same num_ctx as real calls: otherwise Ollama reloads the model on the first turn
                payload = {
                    "model": model_id,
                    "messages": [],
                    "keep_alive": self._keep_alive,
                    "options": {"num_ctx": self._context_tokens},
                }
                async with self._slot(model_id):
                    await self._post("/api/chat", payload)
                logger.info("warmed up model %s", model_id)
            except LLMError:
                logger.warning("could not warm up model %s; is it pulled?", model_id)

    def _slot(self, model_id: str) -> AbstractAsyncContextManager[None]:
        return self._gate.use(model_id) if self._gate else contextlib.nullcontext()

    def _chat_payload(
        self, model_id: str, messages: Sequence[ChatMessage], temperature: float, *, stream: bool
    ) -> dict[str, object]:
        return {
            "model": model_id,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "stream": stream,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": self._context_tokens,
                "num_predict": self._max_output_tokens,  # see DEFAULT_MAX_OUTPUT_TOKENS
            },
        }

    async def _post(self, path: str, payload: dict[str, object]) -> httpx.Response:
        try:
            response = await self._client.post(path, json=payload)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request to {path} failed: {exc}") from exc


def ollama_unloader(client: httpx.AsyncClient) -> Unload:
    """An unload function for ModelSwapGate: ``keep_alive: 0`` makes Ollama free the model at once."""

    async def unload(model_id: str) -> None:
        response = await client.post("/api/generate", json={"model": model_id, "keep_alive": 0})
        response.raise_for_status()

    return unload


def _delta_from_line(line: str) -> str:
    """Extract the text delta from one NDJSON line; ignore blank or malformed lines."""
    if not line.strip():
        return ""
    try:
        chunk = json.loads(line)
    except json.JSONDecodeError:
        logger.warning("skipping malformed Ollama stream line")
        return ""
    if "error" in chunk:
        raise LLMError(f"Ollama error: {chunk['error']}")
    return chunk.get("message", {}).get("content", "")
