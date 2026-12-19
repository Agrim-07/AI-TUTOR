"""Strands Agents path: the REAL strands Agent and OllamaModel run; only the ollama HTTP client is faked.

Proves: requests carry our system prompt, history, num_ctx and keep_alive; JSON mode reaches Ollama;
streaming yields deltas; failures become LLMError; nothing is printed; no boto3 session is ever created
(the CLI on this machine is logged in as AWS root); and a full teach -> check -> grade turn runs through
Strands for the teaching and assessment jobs.
"""

import json

import boto3
import ollama
import pytest

from fakes import RecordingJobRunner, bag_of_words
from tutor.app import build_router, build_tutor, hosted_job_report
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.config.settings import ModelProvider
from tutor.llm.base import ChatMessage, LLMError, LLMProvider, Role
from tutor.llm.ollama_gate import ModelSwapGate
from tutor.llm.router import Job, ModelRouter, RouterConfigError
from tutor.llm.routing_provider import RoutingProvider
from tutor.llm.strands_provider import StrandsOllamaProvider
from tutor.teaching import prompts

CHUNK = "An operating system manages hardware and gives programs services through system calls."
IDEA = "programs ask the operating system for services"
COLLEGE = ["yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics", "sample"]


def _chunks(text: str, pieces: int = 3):
    size = max(1, len(text) // pieces)
    parts = [text[i : i + size] for i in range(0, len(text), size)]
    out = [ollama.ChatResponse(model="m", message=ollama.Message(role="assistant", content=p)) for p in parts]
    out.append(
        ollama.ChatResponse(
            model="m",
            message=ollama.Message(role="assistant", content=""),
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            total_duration=1_000_000,
        )
    )
    return out


class FakeOllamaChat:
    """Replaces ollama.AsyncClient.chat; answers by looking at the system prompt, records every request."""

    def __init__(self, reply=None) -> None:
        self.requests: list[dict] = []
        self.reply = reply or self.default_reply

    @staticmethod
    def default_reply(request: dict) -> str:
        system = request["messages"][0]["content"] if request["messages"][0]["role"] == "system" else ""
        if system.startswith(prompts.QUESTION_SYSTEM[:40]):
            return json.dumps({"question": "Why do programs use system calls?", "required_ideas": [IDEA]})
        if system.startswith(prompts.GRADER_SYSTEM[:40]):
            return json.dumps({"ideas": [{"idea": IDEA, "present": True, "evidence": "ask the operating system"}]})
        return CHUNK

    def install(self, monkeypatch) -> "FakeOllamaChat":
        async def chat(client, **request):
            self.requests.append(request)
            text = self.reply(request)

            async def stream():
                for chunk in _chunks(text):
                    yield chunk

            return stream()

        monkeypatch.setattr(ollama.AsyncClient, "chat", chat)
        return self


class DirectFake(LLMProvider):
    """The non-Strands backend in end-to-end tests (claims, routing, embeddings)."""

    def __init__(self) -> None:
        self.models: list[str] = []

    async def complete(self, model_id, messages, *, temperature=0.2, json_mode=False):
        self.models.append(model_id)
        return json.dumps({"claims": []})

    def stream(self, model_id, messages, *, temperature=0.2):
        raise AssertionError("teaching must stream through Strands, not the direct backend")

    async def embed(self, model_id, texts):
        return [bag_of_words(t) for t in texts]


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    """Fail loudly if anything on the Strands path tries to build an AWS session or client."""

    def refuse(*args, **kwargs):
        raise AssertionError("boto3 must never be used on the Strands/Ollama path")

    monkeypatch.setattr(boto3, "client", refuse)
    monkeypatch.setattr(boto3.session.Session, "__init__", refuse)


def provider():
    return StrandsOllamaProvider("http://localhost:11434", 6144, "30m", embedder=DirectFake())


MESSAGES = [
    ChatMessage(Role.SYSTEM, "You are a tutor."),
    ChatMessage(Role.USER, "Earlier question"),
    ChatMessage(Role.ASSISTANT, "Earlier answer"),
    ChatMessage(Role.USER, "Teach system calls"),
]


async def test_stream_runs_a_real_strands_agent_with_our_options(monkeypatch, capsys):
    fake = FakeOllamaChat().install(monkeypatch)
    text = "".join([d async for d in provider().stream("qwen2.5:3b", MESSAGES, temperature=0.4)])
    assert text == CHUNK
    request = fake.requests[0]
    assert request["model"] == "qwen2.5:3b" and request["keep_alive"] == "30m"
    assert request["options"]["num_ctx"] == 6144 and request["options"]["temperature"] == 0.4
    assert request["options"]["num_predict"] == 2048  # same cap as the direct path
    assert "format" not in request
    roles = [(m["role"], m["content"]) for m in request["messages"]]
    assert roles == [
        ("system", "You are a tutor."),
        ("user", "Earlier question"),
        ("assistant", "Earlier answer"),
        ("user", "Teach system calls"),
    ]
    assert capsys.readouterr().out == ""  # callback_handler=None: Strands prints nothing


async def test_complete_passes_json_mode_and_returns_the_final_text(monkeypatch):
    fake = FakeOllamaChat(lambda request: '{"ok": true}').install(monkeypatch)
    assert await provider().complete("llama3.2:3b", MESSAGES, json_mode=True) == '{"ok": true}'
    assert fake.requests[0]["format"] == "json"


async def test_failures_become_llm_errors(monkeypatch):
    async def down(client, **request):
        raise ollama.ResponseError("model 'x' not found", 404)

    monkeypatch.setattr(ollama.AsyncClient, "chat", down)
    with pytest.raises(LLMError, match="Strands"):
        await provider().complete("x", MESSAGES)
    with pytest.raises(LLMError):
        [d async for d in provider().stream("x", MESSAGES)]
    with pytest.raises(LLMError, match="end with a user message"):
        await provider().complete("x", MESSAGES[:3])


def test_router_prefixes_only_configured_jobs_on_ollama(settings):
    router = build_router(settings)
    assert router.model_for(Job.TEACHING).startswith("strands:")
    assert router.model_for(Job.ASSESSMENT).startswith("strands:")
    assert router.model_for(Job.SOLUTIONS).startswith("strands:")
    assert not router.model_for(Job.EMBEDDING).startswith("strands:")
    assert not router.model_for(Job.ROUTING).startswith("strands:")
    off = build_router(settings.model_copy(update={"use_strands": False}))
    assert not off.model_for(Job.TEACHING).startswith("strands:")
    assert hosted_job_report(settings, router) == {}  # Strands on Ollama is local: no privacy banner
    with pytest.raises(RouterConfigError, match="unknown jobs"):
        ModelRouter(router.jobs, router.models, "ollama", "small", frozenset({"dance"})).validate()
    hosted = ModelRouter(router.jobs, router.models, ModelProvider.OPENAI_COMPATIBLE.value, "small")
    assert hosted.strands_jobs == frozenset()


async def test_full_teaching_turn_runs_writer_and_assessor_through_strands(settings, monkeypatch):
    fake = FakeOllamaChat().install(monkeypatch)
    direct = DirectFake()
    llm = RoutingProvider("ollama", {"ollama": direct, "strands": provider()})
    jobs = RecordingJobRunner()
    tutor = build_tutor(settings, llm=llm, jobs=jobs)

    async def say(text):
        return [p async for p in tutor.handle(InboundMessage("user_12345", text))]

    for text in ["", *COLLEGE]:
        await say(text)
    taught = await say("next")
    streamed = "".join(p for p in taught if isinstance(p, str))
    assert CHUNK.split()[0] in streamed
    question = [p for p in taught if isinstance(p, OutboundReply)][-1].text
    assert "system calls" in question
    graded = await say("Programs ask the operating system to do privileged work for them.")
    assert "understood" in " ".join(p.text for p in graded if isinstance(p, OutboundReply)).lower()

    router = build_router(settings)
    models = [r["model"] for r in fake.requests]
    teaching = router.model_for(Job.TEACHING).removeprefix("strands:")
    assessment = router.model_for(Job.ASSESSMENT).removeprefix("strands:")
    assert teaching in models and assessment in models  # writer AND assessor went through Strands
    assert all(not m.startswith("strands:") for m in direct.models)  # direct backend got no Strands job


async def test_strands_and_direct_paths_share_one_model_swap_gate(monkeypatch):
    """A Strands call for another model drains and unloads what the direct path loaded (same Ollama)."""
    FakeOllamaChat().install(monkeypatch)
    unloaded: list[str] = []

    async def unload(model_id):
        unloaded.append(model_id)

    gate = ModelSwapGate(unload)
    strands_llm = StrandsOllamaProvider("http://localhost:11434", 6144, "30m", embedder=DirectFake(), gate=gate)
    async with gate.use("qwen2.5:3b"):  # what the direct provider does around its own calls
        pass
    await strands_llm.complete("llama3.2:3b", MESSAGES)
    assert unloaded == ["qwen2.5:3b"] and gate.resident == "llama3.2:3b"
