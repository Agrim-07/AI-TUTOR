"""Amazon Bedrock through Strands Agents: the same agent setup as the Ollama path, on Strands' BedrockModel.

Switching is one setting: MODEL_PROVIDER=bedrock. The router then gives every job an unprefixed Bedrock
model id (or inference-profile id, e.g. ``global.``/``apac.``/``us.``) from BEDROCK_*_MODEL_ID in .env,
and RoutingProvider sends those calls here. Chat runs as Strands Agents; embeddings call Bedrock's
InvokeModel directly (Strands has no embeddings API) with the Titan Text Embeddings request shape.

Security and privacy:
- Credentials come ONLY from the standard boto3 credential chain (env vars, shared config, SSO, instance
  role). Nothing here reads, writes or logs credentials; there is no key setting.
- Nothing touches AWS until the first real call: no session or client is created at construction, so the
  app starts (and tests run) without AWS. Unit tests mock botocore and block sockets.
- Region and model ids come from settings (.env), never from code.
- Errors surface as LLMError with only the exception type name (AWS messages can include account ids).
- With MODEL_PROVIDER=bedrock, prompts and student answers leave this machine for AWS (docs/PRIVACY.md).
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Sequence
from typing import Any

from tutor.llm.base import LLMError
from tutor.llm.strands_provider import StrandsProvider

DEFAULT_MAX_TOKENS = 2048
READ_TIMEOUT_SECONDS = 300


def bedrock_available() -> bool:
    """True when boto3 and Strands' Bedrock model are importable (boto3 ships with strands-agents)."""
    try:
        import boto3  # noqa: F401
        from strands.models.bedrock import BedrockModel  # noqa: F401
    except ImportError:
        return False
    return True


class StrandsBedrockProvider(StrandsProvider):
    """LSP: an ordinary LLMProvider; the router decides which jobs come here."""

    def __init__(
        self,
        region: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        guardrail_id: str = "",
        guardrail_version: str = "DRAFT",
    ) -> None:
        if not region.strip():
            raise ValueError("BEDROCK_REGION is empty")
        self._region = region.strip()
        self._max_tokens = max_tokens
        self._guardrail = {"guardrail_id": guardrail_id, "guardrail_version": guardrail_version} if guardrail_id else {}
        self._session: Any = None
        self._runtime: Any = None
        self._lock = threading.Lock()

    def _boto_session(self) -> Any:
        """One boto3 session, created on first use; boto3 resolves credentials through its standard chain."""
        with self._lock:
            return self._boto_session_unlocked()

    def _client_config(self) -> Any:
        from botocore.config import Config

        return Config(read_timeout=READ_TIMEOUT_SECONDS, retries={"max_attempts": 3, "mode": "standard"})

    def _model(self, model_id: str, temperature: float, json_mode: bool) -> Any:
        """A BedrockModel per call (cheap; shares the session). JSON mode relies on the prompt + our parser."""
        from strands.models.bedrock import BedrockModel

        return BedrockModel(
            boto_session=self._boto_session(),
            boto_client_config=self._client_config(),
            model_id=model_id,
            temperature=temperature,
            max_tokens=self._max_tokens,
            **self._guardrail,
        )

    async def embed(self, model_id: str, texts: Sequence[str]) -> list[list[float]]:
        """Titan-style embeddings via InvokeModel, one text per request (that API takes one input)."""
        try:
            return [await asyncio.to_thread(self._embed_one, model_id, text) for text in texts]
        except LLMError:
            raise
        except Exception as exc:  # boundary: botocore raises many types
            raise LLMError(f"Bedrock embedding failed: {type(exc).__name__}") from exc

    def _embed_one(self, model_id: str, text: str) -> list[float]:
        with self._lock:
            if self._runtime is None:
                self._runtime = self._boto_session_unlocked().client("bedrock-runtime", config=self._client_config())
            runtime = self._runtime
        response = runtime.invoke_model(
            modelId=model_id,
            body=json.dumps({"inputText": text}),
            contentType="application/json",
            accept="application/json",
        )
        vector = json.loads(response["body"].read()).get("embedding")
        if not isinstance(vector, list) or not vector:
            raise LLMError("Bedrock embedding response has no 'embedding' list (is this a Titan embed model?)")
        return [float(x) for x in vector]

    def _boto_session_unlocked(self) -> Any:
        """Callers hold self._lock."""
        if self._session is None:
            import boto3

            self._session = boto3.Session(region_name=self._region)
        return self._session

    async def warm_up(self, model_ids: Sequence[str]) -> None:
        """Hosted models have no load step."""
        return None
