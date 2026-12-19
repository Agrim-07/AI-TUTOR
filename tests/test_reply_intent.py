"""Item 1 regression: while a check question is pending, non-answers are never graded or recorded."""

import json

import pytest

from fakes import RecordingJobRunner, ScriptedLLM
from tutor.app import build_tutor
from tutor.assessment.reply_intent import ReplyKind, classify_reply, looks_unrelated
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.domain.models import SubjectRef
from tutor.repositories.sqlite import SQLiteAttemptRepository, SQLiteDatabase, SQLiteMisconceptionRepository

CHUNK = "An operating system manages hardware and gives programs services through system calls."
IDEA = "programs ask the operating system for services"
Q1 = {"question": "Why do programs use system calls?", "required_ideas": [IDEA], "misconceptions": []}
Q2 = {"question": "What would a program lose without system calls?", "required_ideas": [IDEA], "misconceptions": []}
GOOD = {"ideas": [{"idea": IDEA, "present": True, "evidence": "ask the OS"}], "misconception": None}
COLLEGE = ["yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics", "sample"]
SCOPED = SubjectRef("user_12345", "TCS 514", "course=b.tech cse sem 5")


@pytest.mark.parametrize(
    ("text", "kind", "topic"),
    [
        ("next", ReplyKind.MOVE_ON, None),
        ("Skip this", ReplyKind.MOVE_ON, None),
        ("let's move on", ReplyKind.MOVE_ON, None),
        ("teach me paging", ReplyKind.MOVE_ON, "paging"),
        ("Can you explain deadlocks?", ReplyKind.MOVE_ON, "deadlocks"),
        ("please switch to CPU scheduling", ReplyKind.MOVE_ON, "CPU scheduling"),
        ("tell me about virtual memory.", ReplyKind.MOVE_ON, "virtual memory"),
        ("help", ReplyKind.HELP, None),
        ("ok", ReplyKind.CHATTER, None),
        ("thanks!", ReplyKind.CHATTER, None),
        ("??", ReplyKind.CHATTER, None),
        ("🙂", ReplyKind.CHATTER, None),
        ("What is a TLB?", ReplyKind.QUESTION_BACK, None),
        ("how does this relate to paging?", ReplyKind.QUESTION_BACK, None),
        ("explain it again", ReplyKind.QUESTION_BACK, None),
        ("can you explain that again?", ReplyKind.QUESTION_BACK, None),
        # real answers, including unsure or question-shaped ones, still go to the grader
        ("Programs ask the OS to do privileged work for them", ReplyKind.ANSWER, None),
        ("is it because the OS shares the CPU?", ReplyKind.ANSWER, None),
        ("it stops programs clashing?", ReplyKind.ANSWER, None),
        ("do you mean they need the kernel because hardware is protected", ReplyKind.ANSWER, None),
        ("I like football", ReplyKind.ANSWER, None),  # rules cannot know; the grader layer decides
    ],
)
def test_rules_classify_replies(text, kind, topic):
    intent = classify_reply(text)
    assert intent.kind is kind
    assert intent.topic == topic


def test_unrelated_needs_zero_overlap_with_the_question_or_lesson():
    assert looks_unrelated("I like playing football on weekends", Q1["question"], IDEA, CHUNK)
    assert not looks_unrelated("the operating system does magic", Q1["question"], IDEA, CHUNK)
    assert not looks_unrelated("programs would clash", Q1["question"], IDEA, CHUNK)  # 'programs' overlaps


# ---------------------------------------------------------------- through the real tutor core


async def setup(settings, completions):
    llm = ScriptedLLM([json.dumps(c) for c in completions], stream_text=CHUNK)
    tutor = build_tutor(settings, llm=llm, jobs=RecordingJobRunner())
    for text in ["", *COLLEGE]:
        await say(tutor, text)
    await say(tutor, "next")  # teaches the first concept and asks Q1
    return tutor, llm


async def say(tutor, text):
    return [p async for p in tutor.handle(InboundMessage("user_12345", text))]


def text_of(parts):
    return " ".join(p.text if isinstance(p, OutboundReply) else p for p in parts)


def recorded(settings):
    database = SQLiteDatabase(settings.sqlite_path)
    attempts = SQLiteAttemptRepository(database).for_subject(SCOPED)
    misconceptions = SQLiteMisconceptionRepository(database).for_subject(SCOPED)
    return attempts, misconceptions


def grader_calls(llm):
    return [c for c in llm.calls if c[0] == "complete" and "Student answer:" in c[2][-1].content]


@pytest.mark.parametrize("message", ["ok", "help", "What is a TLB?", "explain it again", "??"])
async def test_non_answers_keep_the_check_open_and_record_nothing(settings, message):
    tutor, llm = await setup(settings, [Q1])
    reply = await say(tutor, message)
    assert f"Check question: {Q1['question']}" in text_of(reply)
    assert reply[-1].buttons == ["I don't know", "I already know this", "skip"]
    assert grader_calls(llm) == []
    assert recorded(settings) == ([], [])


async def test_topic_request_leaves_the_check_uncounted_and_teaches_that_topic(settings):
    tutor, llm = await setup(settings, [Q1, Q2])
    reply = text_of(await say(tutor, "teach me process states"))
    assert "(not counted)" in reply and Q2["question"] in reply
    assert "Process concept: process states" in reply  # the lesson header names the requested concept
    assert grader_calls(llm) == []
    assert recorded(settings) == ([], [])


async def test_skip_moves_to_the_next_planned_topic_without_grading(settings):
    tutor, llm = await setup(settings, [Q1, Q2])
    reply = text_of(await say(tutor, "skip"))
    assert "(not counted)" in reply and Q2["question"] in reply
    assert grader_calls(llm) == [] and recorded(settings) == ([], [])


async def test_unrelated_text_flagged_by_the_grader_is_not_recorded(settings):
    off_topic = {
        "ideas": [{"idea": IDEA, "present": False}],
        "misconception": "thinks football is about system calls",
        "not_an_answer": True,
    }
    tutor, _ = await setup(settings, [Q1, off_topic, GOOD])
    reply = text_of(await say(tutor, "I like playing football on weekends"))
    assert "haven't counted it" in reply and f"Check question: {Q1['question']}" in reply
    assert recorded(settings) == ([], [])  # no attempt, and above all no invented misconception
    graded = text_of(await say(tutor, "programs ask the OS for services they cannot do alone"))
    assert "Verdict: understood" in graded
    attempts, misconceptions = recorded(settings)
    assert len(attempts) == 1 and misconceptions == []


async def test_a_related_wrong_answer_is_still_graded_even_if_the_grader_says_not_an_answer(settings):
    wrong = {"ideas": [{"idea": IDEA, "present": False}], "misconception": None, "not_an_answer": True}
    tutor, _ = await setup(settings, [Q1, wrong])
    reply = text_of(await say(tutor, "the operating system does it by magic"))
    assert "Verdict:" in reply  # overlap with the lesson: treated as an attempt (conservative)
    attempts, _ = recorded(settings)
    assert len(attempts) == 1
