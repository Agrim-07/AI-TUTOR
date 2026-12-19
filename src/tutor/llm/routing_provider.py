"""Dispatch each call to a backend chosen by the model id's prefix (OCP: a new backend = one registry entry).

Model ids in config/model_router.yaml may be written as ``openai:gpt-4.1-mini`` or ``ollama:qwen2.5:7b``.
Ids without a known prefix go to the default backend (the one named by MODEL_PROVIDER). Only the listed
prefixes count, so Ollama ids such as ``qwen2.5:7b`` (which contain a colon) are never misread.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence

from tutor.llm.base import ChatMessage, LLMError, LLMProvider

LOCAL_BACKENDS = frozenset({"ollama", "strands"})  # strands runs on the local OllamaModel


def split_model_id(model_id: str, known: Sequence[str]) -> tuple[str | None, str]:
    """('openai', 'gpt-4.1-mini') for 'openai:gpt-4.1-mini'; (None, id) when there is no known prefix."""
    prefix, sep, rest = model_id.partition(":")
    if sep and prefix in known and rest:
        return prefix, rest
    return None, model_id


class RoutingProvider(LLMProvider):
    """LSP: behaves exactly like a single LLMProvider to the rest of the app."""

    def __init__(self, default: str, backends: Mapping[str, LLMProvider]) -> None:
        if default not in backends:
            raise ValueError(f"default backend '{default}' is not configured")
        self._default = default
        self._backends = dict(backends)

    def _resolve(self, model_id: str) -> tuple[LLMProvider, str]:
        prefix, bare = split_model_id(model_id, list(KNOWN_PREFIXES))
        name = prefix or self._default
        backend = self._backends.get(name)
        if backend is None:
            raise LLMError(f"model '{model_id}' needs the '{name}' backend, which is not configured (missing API key?)")
        return backend, bare

    async def complete(
        self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2, json_mode: bool = False
    ) -> str:
        """Delegate to the backend that owns this model id."""
        backend, bare = self._resolve(model_id)
        return await backend.complete(bare, messages, temperature=temperature, json_mode=json_mode)

    def stream(self, model_id: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2) -> AsyncIterator[str]:
        """Delegate streaming."""
        backend, bare = self._resolve(model_id)
        return backend.stream(bare, messages, temperature=temperature)

    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        """Delegate embeddings."""
        backend, bare = self._resolve(model_id)
        return await backend.embed(bare, texts)

    async def warm_up(self, model_ids: Sequence[str]) -> None:
        """Warm up only models on local backends (hosted ones have no load step)."""
        for model_id in model_ids:
            backend, bare = self._resolve(model_id)
            await backend.warm_up([bare])


KNOWN_PREFIXES = ("ollama", "openai", "bedrock", "strands")


def hosted_jobs(job_models: Mapping[str, str], default: str) -> dict[str, str]:
    """Jobs whose model runs off this machine: {job: 'backend:model'}."""
    out = {}
    for job, model_id in job_models.items():
        prefix, bare = split_model_id(model_id, list(KNOWN_PREFIXES))
        backend = prefix or default
        if backend not in LOCAL_BACKENDS:
            out[job] = f"{backend}:{bare}"
    return out
