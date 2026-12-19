"""Hosted OpenAI-compatible provider: mocked HTTP only (no real API is ever called), key hygiene, routing."""

import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from tutor.app import build_llm, build_router, hosted_job_report
from tutor.config.settings import ModelProvider
from tutor.llm.base import ChatMessage, LLMError, Role
from tutor.llm.openai_provider import OpenAICompatibleProvider
from tutor.llm.router import Job
from tutor.llm.routing_provider import RoutingProvider, hosted_jobs, split_model_id

KEY = "sk-test-not-a-real-key-123"
MESSAGES = [ChatMessage(Role.SYSTEM, "s"), ChatMessage(Role.USER, "hi")]


def provider(handler):
    client = httpx.AsyncClient(base_url="https://hosted.example/v1", transport=httpx.MockTransport(handler))
    return OpenAICompatibleProvider(client, SecretStr(KEY), max_tokens=100)


async def test_complete_sends_bearer_key_and_json_mode():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    out = await provider(handler).complete("gpt-x", MESSAGES, temperature=0.1, json_mode=True)
    assert out == '{"ok": true}'
    assert seen["auth"] == f"Bearer {KEY}" and seen["path"] == "/v1/chat/completions"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["messages"][1] == {"role": "user", "content": "hi"} and seen["body"]["max_tokens"] == 100


async def test_stream_parses_sse_until_done():
    sse = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        ": keep-alive\n\n"
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        "data: [DONE]\n\n"
        'data: {"choices":[{"delta":{"content":"IGNORED"}}]}\n\n'
    )
    p = provider(lambda r: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
    assert [d async for d in p.stream("gpt-x", MESSAGES)] == ["Hel", "lo"]


async def test_embeddings_are_returned_in_input_order():
    data = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    assert await provider(lambda r: httpx.Response(200, json=data)).embed("emb", ["a", "b"]) == [[1.0], [2.0]]


async def test_errors_never_leak_the_key_or_response_body(caplog):
    def handler(request):
        return httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}})

    with caplog.at_level(logging.DEBUG), pytest.raises(LLMError) as err:
        await provider(handler).complete("gpt-x", MESSAGES)
    assert "401" in str(err.value) and KEY not in str(err.value) and KEY not in caplog.text


async def test_network_failure_becomes_llm_error():
    def handler(request):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMError):
        await provider(handler).complete("gpt-x", MESSAGES)


def test_secret_key_is_masked_in_settings_repr(settings):
    configured = settings.model_copy(update={"openai_api_key": SecretStr(KEY)})
    assert KEY not in repr(configured) and KEY not in str(configured.model_dump())


def test_prefix_split_never_misreads_ollama_ids():
    assert split_model_id("openai:gpt-4.1-mini", ["openai", "ollama"]) == ("openai", "gpt-4.1-mini")
    assert split_model_id("qwen2.5:7b", ["openai", "ollama"]) == (None, "qwen2.5:7b")
    assert split_model_id("ollama:qwen2.5:7b", ["openai", "ollama"]) == ("ollama", "qwen2.5:7b")


class Recorder:
    def __init__(self, name):
        self.name, self.calls = name, []

    async def complete(self, model_id, messages, *, temperature=0.2, json_mode=False):
        self.calls.append(model_id)
        return self.name


async def test_routing_provider_dispatches_by_prefix_and_reports_missing_backend():
    local, hosted = Recorder("local"), Recorder("hosted")
    router = RoutingProvider("ollama", {"ollama": local, "openai": hosted})  # type: ignore[dict-item]
    assert await router.complete("qwen2.5:7b", MESSAGES) == "local"
    assert await router.complete("openai:gpt-x", MESSAGES) == "hosted" and hosted.calls == ["gpt-x"]
    no_key = RoutingProvider("ollama", {"ollama": local})  # type: ignore[dict-item]
    with pytest.raises(LLMError, match="missing API key"):
        await no_key.complete("openai:gpt-x", MESSAGES)


def test_hosted_jobs_report_flags_only_off_machine_models():
    jobs = {"teaching": "openai:gpt-x", "assessment": "llama3.2:3b", "embedding": "ollama:nomic"}
    assert hosted_jobs(jobs, "ollama") == {"teaching": "openai:gpt-x"}
    assert hosted_jobs({"teaching": "gpt-x", "embedding": "ollama:nomic"}, "openai") == {"teaching": "openai:gpt-x"}


def test_default_config_is_fully_local(settings):
    assert hosted_job_report(settings, build_router(settings)) == {}


def test_hosted_provider_needs_key_and_model_ids(settings):
    hosted = settings.model_copy(update={"model_provider": ModelProvider.OPENAI_COMPATIBLE})
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        build_llm(hosted)
    keyed = hosted.model_copy(update={"openai_api_key": SecretStr(KEY)})
    assert isinstance(build_llm(keyed), RoutingProvider)  # no network call is made
    with pytest.raises(Exception, match="unset env var"):
        build_router(keyed)  # model ids not configured yet
    ids = {f"openai_{r}_model_id": f"m-{r}" for r in ("strong", "fast", "verifier", "small", "embed")}
    report = hosted_job_report(keyed.model_copy(update=ids), build_router(keyed.model_copy(update=ids)))
    assert report["assessment"] == "openai:m-verifier" and len(report) == len(Job)


def test_health_exposes_hosted_jobs_for_the_banner(settings):
    from fastapi.testclient import TestClient

    from tutor.channels.web.server import create_web_app

    app = create_web_app(object(), 100, hosted_jobs={"teaching": "openai:gpt-x"})  # type: ignore[arg-type]
    assert TestClient(app).get("/api/health").json()["hosted_jobs"] == {"teaching": "openai:gpt-x"}
