"""End-to-end core flows with a scripted model: profile, syllabus, teaching, subject isolation, sessions."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from fakes import RecordingJobRunner, ScriptedLLM
from tutor.app import build_tutor
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.channels.web.server import create_web_app
from tutor.domain.models import SubjectRef
from tutor.llm.base import LLMError
from tutor.repositories.sqlite import (
    SQLiteDatabase,
    SQLiteMasteryRepository,
    SQLiteMisconceptionRepository,
)

CHUNK = "An operating system manages hardware and gives programs services through system calls."
QUESTION = {
    "question": "Why do programs use system calls?",
    "required_ideas": ["programs ask the operating system for services"],
    "misconceptions": [],
}
GOOD = {
    "ideas": [{"idea": "programs ask the operating system for services", "present": True, "evidence": "ask the OS"}]
}
BAD = {"ideas": [{"idea": "programs ask the operating system for services", "present": False}]}
COLLEGE = ["yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics"]
USER = "user_12345"
SCOPE = "course=b.tech cse sem 5"


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 19, 5, 0, tzinfo=UTC)

    def __call__(self):
        return self.now


def make(settings, completions=(), clock=None, llm=None):
    llm = llm or ScriptedLLM([json.dumps(c) for c in completions], stream_text=CHUNK)
    return build_tutor(settings, llm=llm, jobs=RecordingJobRunner(), clock=clock or Clock())


async def say(tutor, text, user=USER):
    return [p async for p in tutor.handle(InboundMessage(user, text))]


def texts(parts):
    return " ".join(p.text if isinstance(p, OutboundReply) else p for p in parts)


async def onboard_college(tutor, user=USER):
    await say(tutor, "", user)
    for answer in COLLEGE:
        reply = texts(await say(tutor, answer, user))
    assert "upload the official syllabus for TCS 514" in reply
    assert "sample" in reply
    loaded = texts(await say(tutor, "sample", user))
    assert "concepts across 5 units" in loaded and "Silberschatz" in loaded


def concept_rows(view):
    return [c for u in view["map"]["units"] for t in u["topics"] for c in t["concepts"]]


async def test_college_flow_sample_syllabus_next_topic_and_grading(settings):
    tutor = make(settings, [QUESTION, GOOD])
    await onboard_college(tutor)
    taught = await say(tutor, "next")
    assert "Introduction and Processes" in texts(taught)
    assert any(isinstance(p, str) for p in taught)
    graded = texts(await say(tutor, "programs ask the OS for help"))
    assert "understood" in graded
    records = SQLiteMasteryRepository(SQLiteDatabase(settings.sqlite_path)).for_subject(
        SubjectRef(USER, "TCS 514", SCOPE)
    )
    [record] = [m for m in records if m.attempts]
    assert record.progress.value == "practised"


async def test_wrong_answer_stores_misconception_record(settings):
    tutor = make(settings, [QUESTION, BAD])
    await onboard_college(tutor)
    await say(tutor, "next")
    await say(tutor, "something unrelated")
    repo = SQLiteMisconceptionRepository(SQLiteDatabase(settings.sqlite_path))
    [record] = repo.for_subject(SubjectRef(USER, "TCS 514", SCOPE))
    assert record.student_response == "something unrelated"
    assert record.verdict.value == "misunderstood" and "Key ideas" in record.correction


async def test_topic_outside_syllabus_is_flagged_not_silently_taught(settings):
    tutor = make(settings)
    await onboard_college(tutor)
    reply = await say(tutor, "quantum chromodynamics")
    assert "isn't in the TCS 514 syllabus scope" in texts(reply)
    assert "Teach it anyway" in reply[-1].buttons


async def test_matching_a_named_topic_teaches_that_concept(settings):
    tutor = make(settings, [QUESTION])
    await onboard_college(tutor)
    reply = texts(await say(tutor, "teach me deadlocks"))
    assert "Deadlocks" in reply


async def test_exam_profile_imports_gate_config(settings):
    tutor = make(settings)
    await say(tutor, "")
    for answer in ["yes", "2", "gate cs", "in 40 days", "top rank", "180", "none"]:
        reply = texts(await say(tutor, answer))
    assert "for GATE CSE" in reply and "Engineering Mathematics" in reply


async def test_switching_subjects_keeps_history_and_never_mixes_questions(settings):
    tutor = make(settings, [QUESTION, GOOD])
    await onboard_college(tutor)
    await say(tutor, "next")
    await say(tutor, "programs ask the OS for help")
    switched = texts(await say(tutor, "switch to GATE CSE"))
    assert "Engineering Mathematics" in switched  # GATE scope imported, not TCS 514's
    view = tutor.subject_view(USER)
    assert view["active"] == "GATE CSE"
    assert all(c["progress"] == "not started" for c in concept_rows(view))
    assert "Operating system concepts" not in json.dumps(view["map"])
    back = texts(await say(tutor, "switch to TCS 514"))
    assert "history there is intact" in back
    view = tutor.subject_view(USER)
    assert len([c for c in concept_rows(view) if c["progress"] == "practised"]) == 1
    assert set(view["subjects"]) == {"TCS 514", "GATE CSE"}


async def test_state_survives_restart_and_pending_question_resumes(settings):
    clock = Clock()
    tutor = make(settings, [QUESTION], clock=clock)
    await onboard_college(tutor)
    await say(tutor, "next")
    clock.now += timedelta(hours=3)  # implicit session end: no wind-up
    restarted = make(settings, clock=clock)
    resumed = texts(await say(restarted, ""))
    assert "Welcome back" in resumed and QUESTION["question"] in resumed


async def test_users_are_isolated_end_to_end(settings):
    tutor = make(settings, [QUESTION, GOOD])
    await onboard_college(tutor, "alice_1234")
    await onboard_college(tutor, "bobby_1234")
    await say(tutor, "next", "alice_1234")
    await say(tutor, "programs ask the OS for help", "alice_1234")
    repo = SQLiteMasteryRepository(SQLiteDatabase(settings.sqlite_path))
    assert any(m.attempts for m in repo.for_subject(SubjectRef("alice_1234", "TCS 514", SCOPE)))
    assert not repo.for_subject(SubjectRef("bobby_1234", "TCS 514", SCOPE))


class DownLLM(ScriptedLLM):
    async def complete(self, *args, **kwargs):
        raise LLMError("model down")


async def test_model_failure_returns_friendly_message(settings):
    tutor = make(settings, llm=DownLLM([], stream_text="x"))
    await onboard_college(tutor)
    assert "didn't respond" in texts(await say(tutor, "next"))


def test_web_chat_upload_and_subject_endpoints(settings):
    app = create_web_app(make(settings), max_message_chars=50, max_upload_bytes=200_000)
    client = TestClient(app)
    assert client.get("/").status_code == 200

    def chat(message):
        response = client.post("/api/chat", json={"user_id": USER, "message": message})
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    assert chat("")[-1]["type"] == "done"
    for answer in COLLEGE:
        chat(answer)
    sample = Path(settings.samples_dir, "TCS-514_operating_systems.txt").read_bytes()
    response = client.post("/api/upload", data={"user_id": USER}, files={"file": ("os.txt", sample, "text/plain")})
    assert "concepts across 5 units" in response.text
    view = client.get("/api/subject", params={"user_id": USER}).json()
    assert view["active"] == "TCS 514" and view["map"]["counts"]["total"] == 44 and view["plan"]["days"]
    too_big = client.post("/api/upload", data={"user_id": USER}, files={"file": ("x.txt", b"x" * 200_001)})
    assert too_big.status_code == 413
    assert client.get("/api/subject", params={"user_id": "bad id!"}).status_code == 422
    assert client.post("/api/chat", json={"user_id": "bad id!", "message": "x"}).status_code == 422
    assert client.post("/api/chat", json={"user_id": USER, "message": "x" * 51}).status_code == 413


async def test_migrated_user_with_only_learner_requests_is_asked_for_syllabus(settings):
    from tutor.domain.models import Concept, ConceptOrigin, Subject, SubjectKind
    from tutor.repositories.sqlite import SQLiteConceptRepository, SQLiteSubjectRepository

    tutor = make(settings)
    await say(tutor, "")
    for answer in COLLEGE:
        await say(tutor, answer)
    db = SQLiteDatabase(settings.sqlite_path)
    ref = SubjectRef(USER, "TCS 514", SCOPE)
    SQLiteSubjectRepository(db).ensure(Subject(ref, SubjectKind.COLLEGE))
    SQLiteConceptRepository(db).upsert_many(
        ref, [Concept("adhoc/x", "Learner requests", "x", origin=ConceptOrigin.LEARNER_REQUEST)]
    )
    assert "need the syllabus" in texts(await say(tutor, "next"))
