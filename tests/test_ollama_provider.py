import json

import httpx
import pytest

from tutor.llm.base import ChatMessage, LLMError, Role
from tutor.llm.ollama_provider import OllamaProvider

MSGS = [ChatMessage(Role.USER, "hi")]


def provider(handler):
    client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return OllamaProvider(client, context_tokens=4096)


async def test_complete_sends_context_and_json_format():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}})

    assert await provider(handler).complete("m", MSGS, json_mode=True) == "{}"
    assert seen["format"] == "json"
    assert seen["options"]["num_ctx"] == 4096
    assert seen["options"]["num_predict"] == 2048  # caps runaway generations (JSON-mode whitespace)
    assert seen["stream"] is False


async def test_stream_yields_deltas_and_skips_bad_lines():
    lines = [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}}, {"done": True}]
    body = "\n".join(json.dumps(x) for x in lines) + "\nnot-json\n"

    def handler(request):
        return httpx.Response(200, content=body.encode())

    parts = [p async for p in provider(handler).stream("m", MSGS)]
    assert "".join(parts) == "Hello"


async def test_stream_error_line_raises():
    def handler(request):
        return httpx.Response(200, content=b'{"error": "model not found"}\n')

    with pytest.raises(LLMError):
        _ = [p async for p in provider(handler).stream("m", MSGS)]


async def test_http_error_becomes_llm_error():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    with pytest.raises(LLMError):
        await provider(handler).complete("m", MSGS)


async def test_embed_returns_vectors():
    def handler(request):
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    assert await provider(handler).embed("e", ["x"]) == [[0.1, 0.2]]
