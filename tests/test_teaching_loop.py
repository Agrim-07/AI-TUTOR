"""Stage 4: P05 memory layers, P03 verification and gap re-teach, no repeated questions, claims to verify."""

import json
from datetime import UTC, datetime, timedelta

from fakes import RecordingJobRunner, ScriptedLLM
from tutor.app import build_tutor
from tutor.assessment import memory
from tutor.assessment.assessor import Assessor
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.domain.models import Attempt, ClaimStatus, MemoryLayer, SubjectRef, Verdict
from tutor.llm.base import LLMError
from tutor.llm.router import ModelRouter
from tutor.repositories.sqlite import (
    SQLiteAttemptRepository,
    SQLiteClaimRepository,
    SQLiteDatabase,
    SQLiteLessonRepository,
    SQLiteMasteryRepository,
    SQLiteMisconceptionRepository,
    SQLiteTraceRepository,
)

REF = SubjectRef("u", "TCS 514")
T0 = datetime(2026, 12, 19, 5, 0, tzinfo=UTC)
CHUNK = "An operating system manages hardware and gives programs services through system calls."
IDEA = "programs ask the operating system for services"
Q1 = {"question": "Why do programs use system calls?", "required_ideas": [IDEA], "misconceptions": []}
Q2 = {"question": "What would a program lose without system calls?", "required_ideas": [IDEA], "misconceptions": []}
GOOD = {"ideas": [{"idea": IDEA, "present": True, "evidence": "ask the OS"}]}
BAD = {"ideas": [{"idea": IDEA, "present": False}]}
CLAIMS = {"claims": ["An operating system manages hardware.", "Unicorns schedule the CPU every morning."]}
COLLEGE = ["yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics", "sample"]
SCOPED = SubjectRef("user_12345", "TCS 514", "course=b.tech cse sem 5")


def attempt(verdict, minutes, question="q", reasoning_ok=True):
    return Attempt(REF, "c", f"{question}{minutes}", "a", verdict, reasoning_ok, None, T0 + timedelta(minutes=minutes))


# ---------------------------------------------------------------- P05 pure rules


def test_one_answer_never_sets_a_layer():
    decision = memory.assess(MemoryLayer.UNKNOWN, 0, [attempt(Verdict.UNDERSTOOD, 0)])
    assert decision.layer is MemoryLayer.UNKNOWN and "2 needed" in decision.reason


def test_quick_retry_is_not_independent_evidence():
    attempts = [attempt(Verdict.MISUNDERSTOOD, 0), attempt(Verdict.UNDERSTOOD, 5)]
    assert memory.assess(MemoryLayer.UNKNOWN, 0, attempts).layer is MemoryLayer.UNKNOWN


def test_same_question_again_is_not_independent():
    attempts = [attempt(Verdict.UNDERSTOOD, 0, "same"), attempt(Verdict.UNDERSTOOD, 90, "same")]
    attempts[1] = Attempt(REF, "c", attempts[0].question, "a", Verdict.UNDERSTOOD, True, None, T0 + timedelta(hours=2))
    assert memory.assess(MemoryLayer.UNKNOWN, 0, attempts).layer is MemoryLayer.UNKNOWN


def test_two_independent_correct_answers_reach_a_with_logged_reason():
    decision = memory.assess(MemoryLayer.UNKNOWN, 0, [attempt(Verdict.UNDERSTOOD, 0), attempt(Verdict.UNDERSTOOD, 60)])
    assert decision.layer is MemoryLayer.A and decision.changed
    assert "understood (19 Dec 05:00), understood (19 Dec 06:00)" in decision.reason


def test_correct_answer_with_wrong_reasoning_is_not_understanding():
    attempts = [attempt(Verdict.UNDERSTOOD, 0, reasoning_ok=False), attempt(Verdict.UNDERSTOOD, 60, reasoning_ok=False)]
    decision = memory.assess(MemoryLayer.UNKNOWN, 0, attempts)
    assert decision.layer is MemoryLayer.B and "flawed reasoning" in decision.reason


def test_layers_move_down_and_up_with_hysteresis():
    history = [attempt(Verdict.UNDERSTOOD, 0), attempt(Verdict.UNDERSTOOD, 60)]
    a = memory.assess(MemoryLayer.UNKNOWN, 0, history)
    history.append(attempt(Verdict.MISUNDERSTOOD, 120))
    one_wrong = memory.assess(a.layer, a.independent_count, history)
    assert one_wrong.layer is MemoryLayer.A and not one_wrong.changed  # one new answer cannot move it
    history.append(attempt(Verdict.MISUNDERSTOOD, 180))
    down = memory.assess(a.layer, a.independent_count, history)
    assert down.layer is MemoryLayer.D and down.changed
    history += [attempt(Verdict.UNDERSTOOD, 240), attempt(Verdict.UNDERSTOOD, 300)]
    up = memory.assess(down.layer, down.independent_count, history)
    assert up.layer is MemoryLayer.A


def test_mixed_evidence_maps_to_b_and_c():
    partial = memory.assess(MemoryLayer.UNKNOWN, 0, [attempt(Verdict.UNDERSTOOD, 0), attempt(Verdict.PARTLY, 60)])
    mixed = memory.assess(MemoryLayer.UNKNOWN, 0, [attempt(Verdict.UNDERSTOOD, 0), attempt(None, 60)])
    assert partial.layer is MemoryLayer.B and mixed.layer is MemoryLayer.C


# ---------------------------------------------------------------- no repeated questions


async def test_assessor_never_repeats_an_asked_question(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    llm = ScriptedLLM([json.dumps(Q1), json.dumps(Q1), json.dumps(Q2)])
    question = await Assessor(llm, router).make_question(CHUNK, avoid=(Q1["question"],))
    assert question.prompt == Q2["question"]
    assert "DIFFERENT" in llm.calls[0][2][1].content


async def test_fallback_is_rephrased_if_already_asked(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    first = await Assessor(ScriptedLLM(["x"] * 6), router).make_question(CHUNK)
    again = await Assessor(ScriptedLLM(["x"] * 6), router).make_question(CHUNK, avoid=(first.prompt,))
    assert again.prompt != first.prompt


# ---------------------------------------------------------------- integrated loop


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


async def setup(settings, completions, clock=None):
    jobs = RecordingJobRunner()
    llm = ScriptedLLM([json.dumps(c) for c in completions], stream_text=CHUNK)
    tutor = build_tutor(settings, llm=llm, jobs=jobs, clock=clock or Clock())
    for text in ["", *COLLEGE]:
        await say(tutor, text)
    jobs.jobs.clear()  # deep-analysis job from the syllabus import
    return tutor, jobs, llm


async def say(tutor, text):
    return [p async for p in tutor.handle(InboundMessage("user_12345", text))]


def text_of(parts):
    return " ".join(p.text if isinstance(p, OutboundReply) else p for p in parts)


def db(settings):
    return SQLiteDatabase(settings.sqlite_path)


async def test_i_understand_triggers_a_different_verifying_question(settings):
    tutor, _, _ = await setup(settings, [Q1, Q2, GOOD])
    await say(tutor, "next")
    reply = text_of(await say(tutor, "got it"))
    assert "confirm" in reply and Q2["question"] in reply
    confirmed = text_of(await say(tutor, "programs ask the OS for things"))
    assert "Confirmed: you do know this" in confirmed
    assert [a.question for a in SQLiteAttemptRepository(db(settings)).for_subject(SCOPED)] == [Q2["question"]]


async def test_wrong_answer_offers_gap_reteach_of_only_missing_ideas(settings):
    tutor, _, llm = await setup(settings, [Q1, BAD, Q2])
    await say(tutor, "next")
    graded = await say(tutor, "no clue really, maybe magic")
    assert graded[-1].buttons == ["Explain the gap", "next"]
    reteach = text_of(await say(tutor, "Explain the gap"))
    gap_prompt = next(c for c in llm.calls if c[0] == "stream" and "not yet shown" in c[2][1].content)
    assert IDEA in gap_prompt[2][1].content
    assert Q2["question"] in reteach and Q1["question"] not in reteach.split("check just that part")[-1]
    kinds = [lesson.kind.value for lesson in SQLiteLessonRepository(db(settings)).for_subject(SCOPED)]
    assert kinds == ["teach", "gap re-teach"]


async def test_success_keeps_misconception_and_schedules_retention_check(settings):
    clock = Clock()
    tutor, _, _ = await setup(settings, [Q1, BAD, Q2, GOOD], clock)
    await say(tutor, "next")
    await say(tutor, "magic")
    await say(tutor, "Explain the gap")
    clock.now += timedelta(minutes=10)
    await say(tutor, "programs ask the OS for help")
    [record] = SQLiteMisconceptionRepository(db(settings)).for_subject(SCOPED)
    assert record.resolved_at is not None
    assert record.retention_check_due == clock.now + timedelta(days=3)


async def test_memory_layer_updates_over_sessions_and_is_logged(settings):
    clock = Clock()
    tutor, _, _ = await setup(settings, [Q1, GOOD, Q2, GOOD], clock)
    await say(tutor, "next")
    await say(tutor, "programs ask the OS for help")
    mastery = SQLiteMasteryRepository(db(settings))
    [record] = [m for m in mastery.for_subject(SCOPED) if m.attempts]
    assert record.layer is MemoryLayer.UNKNOWN
    clock.now += timedelta(hours=5)
    await say(tutor, "functions of an OS")  # same concept again, later
    await say(tutor, "they ask the OS for services")
    [record] = [m for m in mastery.for_subject(SCOPED) if m.attempts]
    assert record.layer is MemoryLayer.A and "->" in record.layer_reason
    traces = SQLiteTraceRepository(db(settings)).for_user("user_12345")
    assert any(t["step"] == "layer_change" for t in traces)


async def test_claims_are_queued_unverified_and_invented_ones_dropped(settings):
    tutor, jobs, _ = await setup(settings, [Q1, CLAIMS, "{}"])  # "{}": unusable verifier output
    await say(tutor, "next")
    assert jobs.jobs[0][0].startswith("claims:")
    await jobs.run_all()
    claims = SQLiteClaimRepository(db(settings)).for_subject(SCOPED)
    assert [c.text for c in claims] == ["An operating system manages hardware."]
    assert claims[0].status is ClaimStatus.UNVERIFIED and claims[0].source_model


async def test_near_copy_of_an_asked_question_is_rejected(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    near = {**Q1, "question": "Why do programs use system calls, in your view?"}
    llm = ScriptedLLM([json.dumps(near), json.dumps(Q2)])
    question = await Assessor(llm, router).make_question(CHUNK, avoid=(Q1["question"],))
    assert question.prompt == Q2["question"]


async def test_unmatched_topic_offers_picked_topics_and_click_teaches_it(settings):
    tutor, _, _ = await setup(settings, [{"topics": [1, 99, "x"]}, Q1])
    reply = await say(tutor, "kernel mode switch thingy")
    assert "Did you mean one of these?" in reply[-1].text
    assert reply[-1].buttons == ["Operating system concepts", "Teach it anyway"]  # invalid picks dropped
    taught = text_of(await say(tutor, "Operating system concepts"))
    assert "Operating system concepts" in taught and "📘" in taught


def topics_fixture(n=120):
    from tutor.domain.models import Concept

    return [
        Concept(f"u/t{i}", "Unit", f"topic {i} " + ("memory paging frames" if i == 42 else "misc")) for i in range(n)
    ]


async def test_semantic_matcher_shortlists_large_syllabi_and_caches_per_user(settings):
    from tutor.core.concept_matcher import SemanticMatcher
    from tutor.repositories.sqlite import SQLiteCacheRepository

    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    cache = SQLiteCacheRepository(SQLiteDatabase(settings.sqlite_path))
    llm = ScriptedLLM([json.dumps({"topics": [1]}), json.dumps({"topics": [1]})])
    matcher = SemanticMatcher(llm, router, cache)
    [(_, concept)] = await matcher.suggest("u1", "paging frames", topics_fixture())
    assert concept.concept_id == "u/t42"  # embedding shortlist put it first; the picker chose #1
    listing = next(c for c in llm.calls if c[0] == "complete")[2][1].content
    assert listing.count("\n") < 90  # only the shortlist (80) was sent to the model
    embeds = sum(c[0] == "embed" for c in llm.calls)  # 120 topics = 2 batches of 64, plus the query
    await matcher.suggest("u1", "paging frames", topics_fixture())
    assert sum(c[0] == "embed" for c in llm.calls) == embeds + 1  # second call embeds only the query
    assert cache.get("embed:" + __import__("hashlib").sha256(b"u2").hexdigest()[:16], "x") is None
    assert embeds


async def test_semantic_matcher_falls_back_to_embeddings_and_rejects_offtopic(settings):
    from tutor.core.concept_matcher import SemanticMatcher
    from tutor.repositories.sqlite import SQLiteCacheRepository

    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    cache = SQLiteCacheRepository(SQLiteDatabase(settings.sqlite_path))
    broken = SemanticMatcher(ScriptedLLM(["not json"]), router, cache)
    [(score, concept)] = await broken.suggest(
        "u1", "topic 42 memory paging frames", topics_fixture(10)[:1] + topics_fixture()[42:43]
    )
    assert concept.concept_id == "u/t42" and score >= 0.6
    empty = SemanticMatcher(ScriptedLLM([json.dumps({"topics": []})]), router, cache)
    assert await empty.suggest("u1", "quantum chromodynamics", topics_fixture(5)) == []


async def test_picker_verdict_beats_loose_word_stems(settings):
    # live regression: 'quantum' shares the stem 'quant' with 'quantitative', so word matching alone would
    # offer aptitude topics for a physics question; the picker's in_syllabus=false decision must win.
    from tutor.core.concept_matcher import SemanticMatcher, best_matches
    from tutor.domain.models import Concept
    from tutor.repositories.sqlite import SQLiteCacheRepository

    concepts = [Concept("ga/q", "General Aptitude", "data interpretation", "Quantitative aptitude")]
    assert best_matches("quantum chromodynamics", concepts)  # the loose stem match exists
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    cache = SQLiteCacheRepository(SQLiteDatabase(settings.sqlite_path))
    says_no = SemanticMatcher(ScriptedLLM([json.dumps({"in_syllabus": False, "topics": [1]})]), router, cache)
    assert await says_no.suggest("u1", "quantum chromodynamics", concepts) == []


async def test_off_topic_is_declined_after_the_picker_says_so(settings):
    tutor, _, _ = await setup(settings, [{"in_syllabus": False, "topics": []}])
    reply = await say(tutor, "operating photosynthesis")
    assert "doesn't seem to be in the TCS 514 syllabus scope" in reply[-1].text
    assert reply[-1].buttons == ["Teach it anyway"]


async def test_models_down_falls_back_to_partial_word_matches(settings):
    down, _, down_llm = await setup(settings, ["not json"])

    async def embed_down(model_id, texts):
        raise LLMError("ollama is down")

    down_llm.embed = embed_down
    reply = await say(down, "operating photosynthesis")
    assert "Did you mean one of these?" in reply[-1].text  # partial word match 'operating' is offered
