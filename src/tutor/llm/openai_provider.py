"""OpenAI-compatible hosted provider (OpenAI, Groq, OpenRouter, Together, vLLM, LM Studio, ...).

Uses the de-facto standard endpoints /chat/completions (incl. SSE streaming) and /embeddings.
PRIVACY: everything sent here LEAVES THE MACHINE. The app logs a startup warning and shows a banner
whenever any job is routed to a hosted model (see docs/PRIVACY.md).
SECURITY: the API key comes only from settings (.env); it is sent only in the Authorization header and is
never logged, echoed in errors or stored.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Sequence

import httpx
from pydantic import SecretStr

from tutor.llm.base import ChatMessage, LLMError, LLMProvider

logger = logging.getLogger(__name__)

SSE_PREFIX = "data:"
SSE_DONE = "[DONE]"


class OpenAICompatibleProvider(LLMProvider):
    """LLMProvider over an OpenAI-compatible HTTP API (the client's base_url includes the /v1 part)."""

    def __init__(self, client: httpx.AsyncClient, api_key: SecretStr, *, max_tokens: int = 2048) -> None:
        self._client = client
        self._api_key = api_key
        self._max_tokens = max_tokens

    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        """Return the full completion text."""
        payload = self._chat_payload(model_id, messages, temperature, stream=False)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = await self._post_json("/chat/completions", payload)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("hosted model returned an unexpected response shape") from exc

    async def stream(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        """Yield text deltas from a server-sent-event stream."""
        payload = self._chat_payload(model_id, messages, temperature, stream=True)
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload, headers=self._headers()) as r:
                if r.status_code >= 400:
                    raise LLMError(f"hosted model error: HTTP {r.status_code}")
                async for line in r.aiter_lines():
                    delta = _delta_from_sse(line)
                    if delta is None:
                        break
                    if delta:
                        yield delta
        except httpx.HTTPError as exc:
            raise LLMError(f"hosted model unreachable: {type(exc).__name__}") from exc

    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in input order."""
        data = await self._post_json("/embeddings", {"model": model_id, "input": list(texts)})
        try:
            rows = sorted(data["data"], key=lambda row: row.get("index", 0))
            return [row["embedding"] for row in rows]
        except (KeyError, TypeError) as exc:
            raise LLMError("hosted embedding response had an unexpected shape") from exc

    def _chat_payload(
        self, model_id: str, messages: Sequence[ChatMessage], temperature: float, *, stream: bool
    ) -> dict[str, object]:
        return {
            "model": model_id,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": self._max_tokens,
            "stream": stream,
        }

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}

    async def _post_json(self, path: str, payload: dict[str, object]) -> dict:
        try:
            response = await self._client.post(path, json=payload, headers=self._headers())
        except httpx.HTTPError as exc:
            raise LLMError(f"hosted model unreachable: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            # Never include the body: some providers echo request headers or partial keys in errors.
            raise LLMError(f"hosted model error: HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError("hosted model returned invalid JSON") from exc


def _delta_from_sse(line: str) -> str | None:
    """Text delta of one SSE line; '' for keep-alives/role-only chunks; None at the end of the stream."""
    line = line.strip()
    if not line.startswith(SSE_PREFIX):
        return ""
    body = line[len(SSE_PREFIX) :].strip()
    if body == SSE_DONE:
        return None
    try:
        chunk = json.loads(body)
    except ValueError as exc:
        raise LLMError("hosted stream sent an invalid chunk") from exc
    if "error" in chunk:
        raise LLMError("hosted model reported an error mid-stream")
    choices = chunk.get("choices") or [{}]
    return (choices[0].get("delta") or {}).get("content") or ""
