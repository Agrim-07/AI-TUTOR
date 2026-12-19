"""Item 3: Bedrock through Strands Agents, behind the same router. Fully mocked: no AWS call is possible.

The real Strands Agent and BedrockModel run; only botocore's API-call layer is replaced. Sockets are
blocked, and AWS env vars point at dummy values so the real credential files are never read.
"""

import io
import json
import socket

import boto3
import botocore.client
import pytest

from tutor.app import build_llm, build_router, hosted_job_report
from tutor.config.settings import ModelProvider, ModelTier
from tutor.llm.base import ChatMessage, LLMError, Role
from tutor.llm.router import Job
from tutor.llm.strands_bedrock_provider import StrandsBedrockProvider

PROFILE_ID = "apac.anthropic.example-model-v1:0"  # shape of an inference-profile id; never sent anywhere
EMBED_ID = "amazon.titan-embed-text-v2:0"
MESSAGES = [ChatMessage(Role.SYSTEM, "You are a tutor."), ChatMessage(Role.USER, "Explain paging.")]
IDS = {
    "bedrock_strong_model_id": PROFILE_ID,
    "bedrock_fast_model_id": PROFILE_ID,
    "bedrock_verifier_model_id": PROFILE_ID,
    "bedrock_small_model_id": PROFILE_ID,
    "bedrock_embed_model_id": EMBED_ID,
}


def stream_events(*parts):
    yield {"messageStart": {"role": "assistant"}}
    for part in parts:
        yield {"contentBlockDelta": {"delta": {"text": part}, "contentBlockIndex": 0}}
    yield {"contentBlockStop": {"contentBlockIndex": 0}}
    yield {"messageStop": {"stopReason": "end_turn"}}
    yield {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7}, "metrics": {"latencyMs": 1}}}


@pytest.fixture
def fake_aws(monkeypatch, tmp_path):
    """Dummy credentials, no files, no network; records every Bedrock API call instead of sending it."""
    for name, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_CONFIG_FILE": str(tmp_path / "no-config"),
        "AWS_EC2_METADATA_DISABLED": "true",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_PROFILE", raising=False)

    real_connect = socket.socket.connect

    def loopback_only(sock, address):  # asyncio on Windows uses a loopback socket pair internally
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1", "localhost"}:
            return real_connect(sock, address)
        raise AssertionError(f"a test tried to open a network connection to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    calls = []
    replies = {"ConverseStream": lambda: {"stream": stream_events("Paging ", "splits memory.")}}

    def fake_api_call(client, operation, params):
        calls.append({"operation": operation, "params": params, "region": client.meta.region_name})
        if operation == "InvokeModel":
            text = json.loads(params["body"])["inputText"]
            return {"body": io.BytesIO(json.dumps({"embedding": [float(len(text)), 1.0]}).encode())}
        return replies[operation]()

    monkeypatch.setattr(botocore.client.BaseClient, "_make_api_call", fake_api_call)
    return calls, replies


async def test_complete_runs_a_strands_agent_on_bedrock(fake_aws):
    calls, _ = fake_aws
    text = await StrandsBedrockProvider("ap-south-1", max_tokens=900).complete(PROFILE_ID, MESSAGES, temperature=0.1)
    assert text == "Paging splits memory."
    [call] = calls
    assert call["operation"] == "ConverseStream" and call["region"] == "ap-south-1"
    params = call["params"]
    assert params["modelId"] == PROFILE_ID
    assert params["system"][0]["text"] == "You are a tutor."
    assert params["messages"][-1]["content"][0]["text"] == "Explain paging."
    assert params["inferenceConfig"]["maxTokens"] == 900 and params["inferenceConfig"]["temperature"] == 0.1
    assert "guardrailConfig" not in params


async def test_stream_yields_deltas(fake_aws):
    parts = [p async for p in StrandsBedrockProvider("us-east-1").stream(PROFILE_ID, MESSAGES)]
    assert "".join(parts) == "Paging splits memory."


async def test_guardrail_is_attached_only_when_configured(fake_aws):
    calls, _ = fake_aws
    await StrandsBedrockProvider("us-east-1", guardrail_id="gr-123", guardrail_version="2").complete(
        PROFILE_ID, MESSAGES
    )
    assert calls[0]["params"]["guardrailConfig"]["guardrailIdentifier"] == "gr-123"
    assert calls[0]["params"]["guardrailConfig"]["guardrailVersion"] == "2"


async def test_embeddings_use_titan_invoke_model(fake_aws):
    calls, _ = fake_aws
    vectors = await StrandsBedrockProvider("us-east-1").embed(EMBED_ID, ["abc", "hello"])
    assert vectors == [[3.0, 1.0], [5.0, 1.0]]
    assert [c["operation"] for c in calls] == ["InvokeModel", "InvokeModel"]
    assert calls[0]["params"]["modelId"] == EMBED_ID


async def test_aws_errors_become_llm_errors_with_no_details(fake_aws):
    _, replies = fake_aws

    def denied():
        raise botocore.exceptions.ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "account 123456789012 is not allowed"}},
            "ConverseStream",
        )

    replies["ConverseStream"] = denied
    with pytest.raises(LLMError) as info:
        await StrandsBedrockProvider("us-east-1").complete(PROFILE_ID, MESSAGES)
    assert "123456789012" not in str(info.value)


def test_empty_region_is_refused():
    with pytest.raises(ValueError, match="BEDROCK_REGION"):
        StrandsBedrockProvider(" ")


# ---------------------------------------------------------------- one setting switches everything


def bedrock_settings(settings, **extra):
    return settings.model_copy(update={"model_provider": ModelProvider.BEDROCK, **IDS, **extra})


def test_switching_needs_only_model_provider_and_creates_no_aws_session(settings, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("no AWS session may exist before the first real call")

    monkeypatch.setattr(boto3.session.Session, "__init__", refuse)
    for tier in ModelTier:
        chosen = bedrock_settings(settings, model_tier=tier)
        router = build_router(chosen)
        assert {router.model_for(job) for job in Job if job is not Job.EMBEDDING} == {PROFILE_ID}
        llm = build_llm(chosen)
        assert isinstance(llm._backends["bedrock"], StrandsBedrockProvider)
        assert set(hosted_job_report(chosen, router)) == {job.value for job in Job}  # all reported as off-machine


def test_ollama_default_never_builds_a_bedrock_backend(settings):
    assert "bedrock" not in build_llm(settings)._backends


async def test_whole_route_from_router_to_bedrock(settings, fake_aws):
    calls, _ = fake_aws
    chosen = bedrock_settings(settings, bedrock_region="eu-west-1")
    model_id = build_router(chosen).model_for(Job.ASSESSMENT)
    assert await build_llm(chosen).complete(model_id, MESSAGES) == "Paging splits memory."
    assert calls[0]["region"] == "eu-west-1" and calls[0]["params"]["modelId"] == PROFILE_ID
