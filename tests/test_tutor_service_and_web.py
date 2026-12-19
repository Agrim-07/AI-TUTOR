import json

from fastapi.testclient import TestClient

from fakes import ScriptedLLM
from tutor.app import build_tutor
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.channels.web.server import create_web_app
from tutor.llm.base import LLMError

QUESTION_JSON = json.dumps(
    {
        "question": "Why does undo use a stack?",
        "required_ideas": ["the most recent change goes first"],
        "misconceptions": [],
    }
)
GRADE_JSON = json.dumps(
    {"ideas": [{"idea": "the most recent change goes first", "present": True, "evidence": "latest change goes first"}]}
)
PROFILE = ["yes", "2", "GATE CSE", "in 2 days", "pass", "120"]


async def collect(tutor, user, text):
    return [p async for p in tutor.handle(InboundMessage(user, text))]


def texts(parts):
    return " ".join(p.text if isinstance(p, OutboundReply) else p for p in parts)


async def test_profile_then_chunk_then_understanding_check(settings):
    llm = ScriptedLLM(
        [QUESTION_JSON, GRADE_JSON], stream_text="A stack is last in first out: the most recent change goes first."
    )
    tutor = build_tutor(settings, llm=llm)
    assert "18 or older" in texts(await collect(tutor, "user_12345", ""))
    for answer in PROFILE:
        reply = texts(await collect(tutor, "user_12345", answer))
    assert "Which topic" in reply
    taught = await collect(tutor, "user_12345", "stacks")
    assert any(isinstance(p, str) for p in taught)  # streamed deltas
    assert "Why does undo use a stack?" in texts(taught)
    graded = texts(await collect(tutor, "user_12345", "the latest change goes first"))
    assert "understood" in graded
    assert '"latest change goes first"' in graded


async def test_resume_after_reload_repeats_question(settings):
    tutor = build_tutor(settings, llm=ScriptedLLM())
    await collect(tutor, "user_12345", "")
    await collect(tutor, "user_12345", "yes")
    assert "Welcome back" in texts(await collect(tutor, "user_12345", ""))


class DownLLM(ScriptedLLM):
    async def complete(self, *args, **kwargs):
        raise LLMError("model down")


async def test_model_failure_returns_friendly_message(settings):
    tutor = build_tutor(settings, llm=DownLLM(stream_text="x"))
    await collect(tutor, "user_12345", "")
    for answer in PROFILE:
        await collect(tutor, "user_12345", answer)
    assert "didn't respond" in texts(await collect(tutor, "user_12345", "stacks"))


def test_web_streams_sse_and_validates(settings):
    app = create_web_app(build_tutor(settings, llm=ScriptedLLM()), max_message_chars=50)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    response = client.post("/api/chat", json={"user_id": "user_12345", "message": ""})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done"
    assert any(e["type"] == "reply" for e in events)
    assert client.post("/api/chat", json={"user_id": "bad id!", "message": "x"}).status_code == 422
    assert client.post("/api/chat", json={"user_id": "user_12345", "message": "x" * 51}).status_code == 413
