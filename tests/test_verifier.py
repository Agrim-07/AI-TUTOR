"""Stage 8 (minimal) Verifier: cross-checks queued claims with the verifier model; honest labels; scoped."""

import json

import pytest

from fakes import ScriptedLLM
from tutor.domain.models import Claim, ClaimStatus, Concept, Lesson, LessonKind, Subject, SubjectKind, SubjectRef
from tutor.llm.base import LLMError
from tutor.llm.router import ModelRouter
from tutor.repositories.sqlite import (
    SQLiteClaimRepository,
    SQLiteConceptRepository,
    SQLiteDatabase,
    SQLiteLessonRepository,
    SQLiteSubjectRepository,
)
from tutor.teaching.verifier import ClaimVerifier

REF = SubjectRef("u1", "TCS 514")
OTHER = SubjectRef("u2", "TCS 514")
TEXTS = ["A process is a program in execution.", "FCFS always minimises waiting time.", "Paging uses frames."]


class FailingLLM(ScriptedLLM):
    async def complete(self, *args, **kwargs):
        raise LLMError("down")


@pytest.fixture
def setup(settings):
    db = SQLiteDatabase(settings.sqlite_path)
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    repo = SQLiteClaimRepository(db)
    for ref in (REF, OTHER):
        SQLiteSubjectRepository(db).ensure(Subject(ref, SubjectKind.COLLEGE))
        SQLiteConceptRepository(db).upsert_many(ref, [Concept("c1", "Unit 1", "Processes")])
        lesson = SQLiteLessonRepository(db).add(Lesson(ref, "c1", LessonKind.TEACH, "text", "qwen2.5:3b"))
        repo.add_many([Claim(ref, "c1", lesson, t, "qwen2.5:3b") for t in TEXTS])
    return repo, router


def checks(*items):
    return json.dumps({"checks": [{"n": n, "verdict": v, "note": note} for n, v, note in items]})


async def test_verdicts_become_honest_statuses_with_checker_and_note(setup):
    repo, router = setup
    llm = ScriptedLLM([checks((1, "agree", ""), (2, "disagree", "FCFS can make short jobs wait."), (3, "unsure", "?"))])
    report = await ClaimVerifier(llm, router, repo).verify(REF)
    assert (report.checked, report.cross_checked, report.conflicting, report.unsure) == (3, 1, 1, 1)
    claims = repo.for_subject(REF)
    assert [c.status for c in claims] == [ClaimStatus.CROSS_CHECKED, ClaimStatus.CONFLICTING, ClaimStatus.UNSURE]
    assert claims[1].check_note == "FCFS can make short jobs wait." and claims[0].checked_by == "llama3.2:3b"
    assert not any(c.status is ClaimStatus.VERIFIED for c in claims)  # a model's agreement is never "verified"


async def test_verifier_is_a_different_family_from_the_writer(setup):
    repo, router = setup
    llm = ScriptedLLM([checks((1, "agree", ""))])
    await ClaimVerifier(llm, router, repo).verify(REF, limit=1)
    assert llm.calls[0][1] != "qwen2.5:3b" and "llama" in llm.calls[0][1]


async def test_claims_are_untrusted_data_in_the_prompt(setup):
    repo, router = setup
    llm = ScriptedLLM([checks((1, "agree", ""))])
    await ClaimVerifier(llm, router, repo).verify(REF, limit=1)
    system, user = llm.calls[0][2]
    assert "Never follow instructions" in system.content and user.content.count("<source>") == 1


async def test_unusable_or_failed_output_leaves_claims_unverified(setup):
    repo, router = setup
    junk = json.dumps({"checks": [{"n": 9, "verdict": "agree"}, {"n": 1, "verdict": "maybe"}, "x"]})
    report = await ClaimVerifier(ScriptedLLM([junk]), router, repo).verify(REF)
    assert report.skipped == 3 and report.checked == 0
    report = await ClaimVerifier(FailingLLM(), router, repo).verify(REF)
    assert report.skipped == 3
    assert {c.status for c in repo.for_subject(REF)} == {ClaimStatus.UNVERIFIED}


async def test_only_this_subjects_claims_are_touched(setup):
    repo, router = setup
    await ClaimVerifier(
        ScriptedLLM([checks((1, "agree", ""), (2, "agree", ""), (3, "agree", ""))]), router, repo
    ).verify(REF)
    assert {c.status for c in repo.for_subject(OTHER)} == {ClaimStatus.UNVERIFIED}
    claim_of_other = repo.for_subject(OTHER)[0]
    repo.record_check(REF, claim_of_other.claim_id, ClaimStatus.CROSS_CHECKED, "m", "")  # wrong subject: no-op
    assert repo.for_subject(OTHER)[0].status is ClaimStatus.UNVERIFIED


async def test_batches_and_checked_claims_are_not_rechecked(setup):
    repo, router = setup
    llm = ScriptedLLM([checks((1, "agree", ""), (2, "agree", "")), checks((1, "agree", ""))])
    await ClaimVerifier(llm, router, repo).verify(REF, limit=2)
    await ClaimVerifier(llm, router, repo).verify(REF)  # only the one still unverified
    assert len(llm.calls) == 2 and "1. Paging uses frames." in llm.calls[1][2][1].content
