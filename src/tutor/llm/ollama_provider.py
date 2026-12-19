"""OllamaProvider: talks to a local Ollama server over its HTTP API."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Sequence

import httpx

from tutor.llm.base import ChatMessage, LLMError, LLMProvider

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """LLMProvider backed by Ollama's /api/chat and /api/embed endpoints.

    DIP: the HTTP client is injected so tests can pass an httpx.MockTransport.
    """

    def __init__(self, client: httpx.AsyncClient, context_tokens: int) -> None:
        self._client = client
        self._context_tokens = context_tokens

    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        """Return the full completion text (non-streaming request)."""
        payload = self._chat_payload(model_id, messages, temperature, stream=False)
        if json_mode:
            payload["format"] = "json"
        response = await self._post("/api/chat", payload)
        return response.json().get("message", {}).get("content", "")

    async def stream(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        """Yield content deltas from Ollama's newline-delimited JSON stream."""
        payload = self._chat_payload(model_id, messages, temperature, stream=True)
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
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

    def _chat_payload(
        self, model_id: str, messages: Sequence[ChatMessage], temperature: float, *, stream: bool
    ) -> dict[str, object]:
        return {
            "model": model_id,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "stream": stream,
            "options": {"temperature": temperature, "num_ctx": self._context_tokens},
        }

    async def _post(self, path: str, payload: dict[str, object]) -> httpx.Response:
        try:
            response = await self._client.post(path, json=payload)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request to {path} failed: {exc}") from exc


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
