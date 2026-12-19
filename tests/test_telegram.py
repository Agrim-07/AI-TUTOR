"""Telegram channel: bridge logic, real adapter handlers with fake updates (no network), log redaction."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from fakes import RecordingJobRunner, ScriptedLLM
from tutor.app import build_tutor, run_telegram
from tutor.channels.base import OutboundReply
from tutor.channels.telegram.bot import NOT_ALLOWED, TelegramAdapter
from tutor.channels.telegram.bridge import (
    TELEGRAM_TEXT_LIMIT,
    TelegramBridge,
    collect,
    parse_allowlist,
    split_text,
    user_id_for,
)
from tutor.core.export_service import ExportedFile, ExportKind
from tutor.logging_setup import JsonFormatter, redact

TOKEN = "1234567890:AAH" + "x" * 32  # shape of a real token; never a real one


class FakeTutor:
    def __init__(self) -> None:
        self.messages = []
        self.uploads = []
        self.exports = []

    async def handle(self, message):
        self.messages.append(message)
        yield "Part one "
        yield "of the lesson."
        yield OutboundReply("Check: why?", ["I don't know"])

    async def upload(self, user_id, filename, data):
        self.uploads.append((user_id, filename, data))
        yield OutboundReply(f"Read {filename}")

    def subject_view(self, user_id):
        return {}

    def export(self, user_id, kind):
        self.exports.append((user_id, kind))
        return ExportedFile("notes.pdf", b"%PDF-1.4") if kind is ExportKind.NOTES else None


def fake_update(text="hi", user_id=42, document=None, photo=None):
    message = SimpleNamespace(
        text=text,
        document=document,
        photo=photo or [],
        reply_text=AsyncMock(),
        reply_document=AsyncMock(),
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_message=message,
        effective_chat=SimpleNamespace(id=user_id),
    )


def fake_context():
    return SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()), error=None)


def adapter_for(tutor, allowed=frozenset(), max_upload=25 * 1024 * 1024):
    return TelegramAdapter(tutor, TOKEN, TelegramBridge(tutor, max_upload, allowed))


def sent_texts(update):
    return [call.args[0] for call in update.effective_message.reply_text.await_args_list]


# ---------------------------------------------------------------- bridge


def test_ids_allowlist_and_splitting():
    assert user_id_for(42) == "tg_42"
    assert parse_allowlist(" 1, 22 ,,") == frozenset({1, 22})
    with pytest.raises(ValueError, match="numeric"):
        parse_allowlist("1, @me")
    long = ("word " * 2000).strip()
    pieces = split_text(long)
    assert all(len(p) <= TELEGRAM_TEXT_LIMIT for p in pieces) and " ".join(pieces) == long


async def test_collect_joins_deltas_then_keeps_replies_and_buttons():
    async def parts():
        yield "Hello "
        yield "there."
        yield OutboundReply("Pick one", ["A", "B"])

    messages = await collect(parts())
    assert [(m.text, m.buttons) for m in messages] == [("Hello there.", []), ("Pick one", ["A", "B"])]


# ---------------------------------------------------------------- adapter handlers


async def test_text_goes_to_the_tutor_under_a_telegram_user_id_with_keyboard_buttons():
    tutor = FakeTutor()
    update = fake_update("teach me paging")
    await adapter_for(tutor)._on_text(update, fake_context())
    assert tutor.messages[0].user_id == "tg_42" and tutor.messages[0].text == "teach me paging"
    calls = update.effective_message.reply_text.await_args_list
    assert [c.args[0] for c in calls] == ["Part one of the lesson.", "Check: why?"]
    keyboard = calls[1].kwargs["reply_markup"].keyboard
    assert keyboard[0][0].text == "I don't know"


async def test_allowlist_refuses_strangers_without_touching_the_tutor():
    tutor = FakeTutor()
    update = fake_update("hi", user_id=7)
    await adapter_for(tutor, allowed=frozenset({42}))._on_text(update, fake_context())
    assert tutor.messages == [] and sent_texts(update) == [NOT_ALLOWED.format(user_id=7)]
    update = fake_update("/whoami", user_id=7)
    await adapter_for(tutor, allowed=frozenset({42}))._on_whoami(update, fake_context())
    assert sent_texts(update) == ["Your Telegram user id: 7"]  # strangers can still learn their own id


async def test_documents_and_photos_take_the_upload_path():
    tutor = FakeTutor()
    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"syllabus")))
    doc = SimpleNamespace(file_name="TCS514.pdf", file_size=8, get_file=AsyncMock(return_value=file))
    update = fake_update(text=None, document=doc)
    await adapter_for(tutor)._on_file(update, fake_context())
    assert tutor.uploads == [("tg_42", "TCS514.pdf", b"syllabus")]
    photo = SimpleNamespace(file_size=8, get_file=AsyncMock(return_value=file))
    update = fake_update(text=None, photo=[SimpleNamespace(file_size=1), photo])
    await adapter_for(tutor)._on_file(update, fake_context())
    assert tutor.uploads[-1] == ("tg_42", "photo.jpg", b"syllabus")  # the largest size is used


async def test_oversized_upload_is_refused_before_downloading():
    tutor = FakeTutor()
    doc = SimpleNamespace(file_name="big.pdf", file_size=30 * 1024 * 1024, get_file=AsyncMock())
    update = fake_update(text=None, document=doc)
    await adapter_for(tutor)._on_file(update, fake_context())
    doc.get_file.assert_not_awaited()
    assert "too large (max 20 MB)" in sent_texts(update)[0]  # Telegram's own 20 MB download limit


async def test_export_commands_send_the_pdf_or_say_nothing_yet():
    tutor = FakeTutor()
    update = fake_update("/notes@StudyTutorBot")
    await adapter_for(tutor)._on_export(update, fake_context())
    sent = update.effective_message.reply_document.await_args.args[0]
    assert sent.filename == "notes.pdf"
    update = fake_update("/pyq")
    await adapter_for(tutor)._on_export(update, fake_context())
    assert sent_texts(update) == ["Nothing to export yet for this subject."]
    assert tutor.exports == [("tg_42", ExportKind.NOTES), ("tg_42", ExportKind.PYQ)]


async def test_onboarding_runs_through_the_real_tutor_core(settings):
    tutor = build_tutor(settings, llm=ScriptedLLM([json.dumps({"claims": []})]), jobs=RecordingJobRunner())
    adapter = adapter_for(tutor)
    update = fake_update(None)
    await adapter._on_start(update, fake_context())
    assert "18 or older" in sent_texts(update)[-1]
    update = fake_update("yes")
    await adapter._on_text(update, fake_context())
    assert "college student" in sent_texts(update)[-1]
    assert tutor.subject_view("tg_42") is not None  # the same core and database as the web app


async def test_bot_refuses_to_start_without_a_token(monkeypatch):
    from tutor.config import settings as settings_module

    monkeypatch.setattr(
        "tutor.app.get_settings", lambda: settings_module.Settings(_env_file=None, telegram_bot_token="")
    )
    with pytest.raises(SystemExit, match="TELEGRAM_BOT_TOKEN"):
        await run_telegram()


# ---------------------------------------------------------------- secrets in logs


def test_bot_token_and_keys_are_redacted_from_log_lines():
    line = f'HTTP Request: POST https://api.telegram.org/bot{TOKEN}/getUpdates "HTTP/1.1 200 OK"'
    assert TOKEN not in redact(line) and "bot<redacted>/getUpdates" in redact(line)
    assert "sk-<redacted>" in redact("key sk-abcdefghijklmnop123")
    assert redact("Authorization: Bearer abc.def-ghi_jkl") == "Authorization: Bearer <redacted>"
    record = logging.LogRecord("httpx", logging.INFO, __file__, 1, "POST %s", (f"/bot{TOKEN}/x",), None)
    assert TOKEN not in JsonFormatter().format(record)
