"""Only a reply to the pending check question is graded (bug of 20 Dec, 08:43).

The learner tapped "I already know this"; while the verify question was being written, a message they had
typed earlier sat in the queue. It was then graded against the new question, with an invented misconception.
Covered here for the core, the web channel and the Telegram channel.
"""

import asyncio
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from fakes import RecordingJobRunner, ScriptedLLM
from test_teaching_loop import CHUNK, COLLEGE, GOOD, Q1, Q2, SCOPED, Clock, db, text_of
from test_telegram import adapter_for, fake_context, fake_update, sent_texts
from tutor.app import build_tutor
from tutor.assessment.rubric import decide_verdict
from tutor.channels.base import InboundMessage
from tutor.channels.telegram.bridge import ChatLog
from tutor.channels.web.server import create_web_app
from tutor.domain.models import IdeaJudgement, SubjectRef
from tutor.repositories.sqlite import SQLiteAttemptRepository, SQLiteMisconceptionRepository

ESSAY = "programs ask the OS for things"  # a good answer to Q1, written before Q2 was shown
USER = "user_12345"


def make(settings, *completions, clock=None):
    llm = ScriptedLLM([json.dumps(c) for c in completions], stream_text=CHUNK)
    return build_tutor(settings, llm=llm, jobs=RecordingJobRunner(), clock=clock or Clock()), llm


def stored(settings, user_id):
    """(attempts, misconceptions) of this user, whatever the channel."""
    ref = SubjectRef(user_id, SCOPED.subject_code, SCOPED.scope)
    return (
        SQLiteAttemptRepository(db(settings)).for_subject(ref),
        SQLiteMisconceptionRepository(db(settings)).for_subject(ref),
    )


async def say(tutor, text, **extra):
    return [p async for p in tutor.handle(InboundMessage(USER, text, **extra))]


async def onboard(tutor):
    for text in ["", *COLLEGE]:
        await say(tutor, text)


# ---------------------------------------------------------------- core


async def test_message_naming_an_earlier_question_is_not_graded(settings):
    tutor, llm = make(settings, Q1, Q2, GOOD)
    await onboard(tutor)
    first = (await say(tutor, "next"))[-1].question_id
    second = (await say(tutor, "got it", reply_to=first))[-1].question_id
    assert first and second and first != second

    reply = await say(tutor, ESSAY, reply_to=first)
    assert "haven't graded" in text_of(reply) and "Verdict" not in text_of(reply)
    assert reply[-1].question_id == second  # the same question is shown again
    assert stored(settings, USER) == ([], [])
    assert len(llm.completions) == 1  # the grader was never called

    assert "Verdict" in text_of(await say(tutor, ESSAY, reply_to=second))
    assert [a.question for a in stored(settings, USER)[0]] == [Q2["question"]]


@pytest.mark.parametrize("text", ["I don't know", "got it", "next", "skip"])
async def test_stale_buttons_do_not_touch_the_new_question(settings, text):
    tutor, _ = make(settings, Q1, Q2)
    await onboard(tutor)
    first = (await say(tutor, "next"))[-1].question_id
    await say(tutor, "got it", reply_to=first)
    reply = text_of(await say(tutor, text, reply_to=first))
    assert "haven't graded" in reply and Q2["question"] in reply
    assert stored(settings, USER) == ([], [])


async def test_without_a_question_id_the_arrival_time_decides(settings):
    clock = Clock()
    tutor, _ = make(settings, Q1, GOOD, clock=clock)
    await onboard(tutor)
    await say(tutor, "next")
    before = await say(tutor, ESSAY, received_at=clock.now - timedelta(minutes=6))
    assert "haven't graded" in text_of(before)
    after = await say(tutor, ESSAY, received_at=clock.now + timedelta(seconds=1))
    assert "Verdict" in text_of(after)


async def test_overlapping_turns_of_one_user_run_one_after_the_other(settings):
    clock = Clock()
    tutor, llm = make(settings, Q1, Q2, GOOD, clock=clock)
    await onboard(tutor)
    await say(tutor, "next")
    writing, release = asyncio.Event(), asyncio.Event()
    complete = llm.complete

    async def slow(*args, **kwargs):
        writing.set()
        await release.wait()
        clock.now += timedelta(minutes=5)
        return await complete(*args, **kwargs)

    llm.complete = slow
    verify = asyncio.create_task(say(tutor, "got it"))
    await writing.wait()
    queued = asyncio.create_task(say(tutor, ESSAY))  # sent while the verify question is being written
    await asyncio.sleep(0)
    release.set()
    assert Q2["question"] in text_of(await verify)
    assert "haven't graded" in text_of(await queued)
    assert stored(settings, USER) == ([], [])


async def test_a_misconception_quoting_another_answer_is_never_stored(settings, monkeypatch):
    tutor, _ = make(settings, Q1)
    await onboard(tutor)
    question = (await say(tutor, "next"))[-1].question_id
    judged = (IdeaJudgement("programs ask the operating system for services", False),)
    foreign = decide_verdict(judged, "the device still works", "words from some other answer")
    monkeypatch.setattr("tutor.assessment.assessor.Assessor.grade", AsyncMock(return_value=foreign))
    assert "Misconception" not in text_of(await say(tutor, "system calls are a kind of cable", reply_to=question))
    attempts, records = stored(settings, USER)
    assert attempts[0].misconception is None and records[0].misconception.startswith("missing ideas")


# ---------------------------------------------------------------- web


def test_web_verify_question_waits_for_a_reply_to_it(settings):
    tutor, llm = make(settings, Q1, Q2, GOOD)
    client = TestClient(create_web_app(tutor, max_message_chars=500))

    def chat(message, reply_to=""):
        body = {"message": message, "reply_to": reply_to}
        response = client.post("/api/chat", json=body, headers={"X-Tutor-Device": USER})
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def question_of(events):
        return next(e["question_id"] for e in reversed(events) if e.get("question_id"))

    for text in ["", *COLLEGE]:
        chat(text)
    first = question_of(chat("next"))
    events = chat("I already know this", first)
    second = question_of(events)
    assert "Verdict" not in json.dumps(events) and stored(settings, USER) == ([], [])

    for seen in (first, ""):  # written under the first question, or on a page that showed none
        stale = chat(ESSAY, seen)
        assert "haven't graded" in stale[0]["text"] and question_of(stale) == second
    assert stored(settings, USER) == ([], []) and len(llm.completions) == 1

    assert "Verdict" in chat(ESSAY, second)[0]["text"]
    assert len(stored(settings, USER)[0]) == 1


def test_web_page_sends_the_question_it_shows():
    script = (create_web_app.__globals__["STATIC_DIR"] / "app.js").read_text(encoding="utf-8")
    assert "reply_to: questionId || questionOnScreen" in script
    assert "send(label, questionId)" in script  # an old button answers its own question, not the newest


# ---------------------------------------------------------------- Telegram


async def start_telegram(settings, *completions):
    tutor, llm = make(settings, *completions)
    adapter = adapter_for(tutor)
    for text in ["", *COLLEGE]:
        await adapter._on_text(fake_update(text), fake_context())
    return adapter, llm


async def send(adapter, update):
    await adapter._on_text(update, fake_context())
    return " ".join(sent_texts(update))


async def test_telegram_message_queued_during_the_verify_question_is_not_graded(settings):
    adapter, llm = await start_telegram(settings, Q1, Q2, GOOD)
    await send(adapter, fake_update("next"))
    known = fake_update("I already know this")
    queued = fake_update(ESSAY)  # sent (and numbered by Telegram) before the bot sends the verify question
    shown = await send(adapter, known)
    assert Q2["question"] in shown and "Verdict" not in shown
    assert stored(settings, "tg_42") == ([], [])

    reply = await send(adapter, queued)
    assert "haven't graded" in reply and "Verdict" not in reply
    assert stored(settings, "tg_42") == ([], []) and len(llm.completions) == 1

    assert "Verdict" in await send(adapter, fake_update(ESSAY))
    assert len(stored(settings, "tg_42")[0]) == 1


async def test_telegram_replayed_update_is_handled_once(settings):
    adapter, _ = await start_telegram(settings, Q1, GOOD)
    await send(adapter, fake_update("next"))
    answer = fake_update(ESSAY)
    assert "Verdict" in await send(adapter, answer)
    answer.effective_message.reply_text.reset_mock()
    assert await send(adapter, answer) == ""
    assert len(stored(settings, "tg_42")[0]) == 1


async def test_telegram_after_a_restart_falls_back_to_message_time(settings):
    adapter, _ = await start_telegram(settings, Q1, GOOD)
    await send(adapter, fake_update("next"))
    adapter._log = ChatLog()  # a restarted bot no longer knows the message numbers
    early = fake_update(ESSAY, sent_at=Clock().now - timedelta(minutes=1))
    assert "haven't graded" in await send(adapter, early)
    assert "Verdict" in await send(adapter, fake_update(ESSAY))


async def test_telegram_ignores_edited_messages():
    adapter = adapter_for(None)
    polling = SimpleNamespace(start_polling=None)
    calls = {}

    async def start_polling(**kwargs):
        calls.update(kwargs)

    async def nothing(*args, **kwargs):
        return None

    polling.start_polling = start_polling
    bot = SimpleNamespace(username="b", get_updates=nothing)
    adapter._app = SimpleNamespace(initialize=nothing, start=nothing, updater=polling, bot=bot)
    await adapter.start()
    assert calls["allowed_updates"] == ["message"]
