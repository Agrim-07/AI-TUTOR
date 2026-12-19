"""P08: subject-isolated data model. Proves no cross-user and no cross-subject leakage."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from tutor.domain.models import (
    Attempt,
    Concept,
    MasteryRecord,
    MisconceptionRecord,
    ProgressStatus,
    ReviewItem,
    Subject,
    SubjectKind,
    SubjectRef,
    Verdict,
    make_scope,
)
from tutor.repositories.sqlite import (
    SQLiteArtifactRepository,
    SQLiteAttemptRepository,
    SQLiteConceptRepository,
    SQLiteDatabase,
    SQLiteMasteryRepository,
    SQLiteMisconceptionRepository,
    SQLiteProfileRepository,
    SQLiteReviewRepository,
    SQLiteSubjectRepository,
    SQLiteSubjectStateRepository,
)
from tutor.repositories.sqlite.migrations import MIGRATIONS, V1_SCHEMA, current_version

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)

# Same NAME, different CODES and topics: must never be mixed.
OS_A = SubjectRef("alice", "tcs 514")
OS_B = SubjectRef("alice", "PCS 514")
BOB_OS_A = SubjectRef("bob", "TCS 514")


@pytest.fixture
def db(tmp_path):
    return SQLiteDatabase(tmp_path / "iso.db")


def register(db, *refs):
    subjects, concepts = SQLiteSubjectRepository(db), SQLiteConceptRepository(db)
    for ref in refs:
        subjects.ensure(Subject(ref, SubjectKind.COLLEGE, title="Operating Systems"))
        concepts.upsert_many(ref, [Concept("u1/scheduling", "Unit 1", f"Scheduling for {ref.subject_code}")])


def test_subject_codes_are_normalized_and_validated():
    assert OS_A.subject_code == "TCS 514"
    with pytest.raises(ValueError):
        SubjectRef("alice", "  ")
    with pytest.raises(ValueError):
        SubjectRef("", "TCS 514")


def test_same_name_different_codes_do_not_share_concepts(db):
    register(db, OS_A, OS_B)
    concepts = SQLiteConceptRepository(db)
    assert [c.topic for c in concepts.list(OS_A)] == ["Scheduling for TCS 514"]
    assert [c.topic for c in concepts.list(OS_B)] == ["Scheduling for PCS 514"]


def test_no_cross_user_leakage(db):
    register(db, OS_A, BOB_OS_A)
    mastery, attempts = SQLiteMasteryRepository(db), SQLiteAttemptRepository(db)
    mastery.upsert(MasteryRecord(OS_A, "u1/scheduling", 0.9, 3, ProgressStatus.PRACTISED))
    attempts.add(Attempt(OS_A, "u1/scheduling", "Q?", "alice's answer", Verdict.UNDERSTOOD))
    assert mastery.for_subject(BOB_OS_A) == []
    assert attempts.for_concept(BOB_OS_A, "u1/scheduling") == []
    assert SQLiteConceptRepository(db).get(BOB_OS_A, "u1/scheduling").topic == "Scheduling for TCS 514"


def test_every_learning_table_is_scoped(db):
    register(db, OS_A, OS_B)
    mis, reviews = SQLiteMisconceptionRepository(db), SQLiteReviewRepository(db)
    state, artifacts = SQLiteSubjectStateRepository(db), SQLiteArtifactRepository(db)
    mis.add(MisconceptionRecord(OS_A, "u1/scheduling", "FCFS picks shortest", Verdict.MISUNDERSTOOD, "x", "y", NOW))
    reviews.upsert(ReviewItem(OS_A, "u1/scheduling", NOW - timedelta(hours=1)))
    state.store(OS_A, {"phase": "await_answer"})
    artifacts.save(OS_A, "plan", {"days": 3})
    assert mis.for_subject(OS_B) == []
    assert reviews.due(OS_B, NOW, 10) == []  # due items of another subject never surface
    assert state.load(OS_B) == {}
    assert artifacts.get(OS_B, "plan") is None
    assert len(reviews.due(OS_A, NOW, 10)) == 1


def test_foreign_keys_block_cross_subject_references(db):
    register(db, OS_A)  # OS_B has no concepts
    with pytest.raises(sqlite3.IntegrityError):
        SQLiteAttemptRepository(db).add(Attempt(OS_B, "u1/scheduling", "Q", "A", Verdict.UNDERSTOOD))
    with pytest.raises(sqlite3.IntegrityError):
        SQLiteMasteryRepository(db).upsert(MasteryRecord(OS_A, "no/such-concept"))


def test_scope_separates_institutions_and_syllabus_versions(db):
    v1 = SubjectRef("alice", "TCS 514", make_scope("DIT", "B.Tech CSE", "2024"))
    v2 = SubjectRef("alice", "TCS 514", make_scope("DIT", "B.Tech CSE", "2025"))
    register(db, v1, v2)
    SQLiteMasteryRepository(db).upsert(MasteryRecord(v1, "u1/scheduling", 1.0))
    assert SQLiteMasteryRepository(db).for_subject(v2) == []
    assert v1.scope == "inst=dit|course=b.tech cse|v=2024"


def test_re_registering_a_subject_never_resets_history(db):
    register(db, OS_A)
    SQLiteMasteryRepository(db).upsert(MasteryRecord(OS_A, "u1/scheduling", 0.7, 2))
    SQLiteSubjectRepository(db).ensure(Subject(OS_A, SubjectKind.COLLEGE, title="renamed"))
    assert SQLiteMasteryRepository(db).get(OS_A, "u1/scheduling").score == 0.7
    assert SQLiteSubjectRepository(db).get(OS_A).title == "Operating Systems"


def test_misconceptions_are_kept_after_resolution(db):
    register(db, OS_A)
    repo = SQLiteMisconceptionRepository(db)
    rid = repo.add(MisconceptionRecord(OS_A, "u1/scheduling", "resp", Verdict.PARTLY, "m", "c", NOW))
    repo.resolve(OS_A, rid, NOW, NOW + timedelta(days=3))
    [record] = repo.for_subject(OS_A)
    assert record.resolved_at == NOW and record.retention_check_due == NOW + timedelta(days=3)
    assert repo.for_subject(OS_A, unresolved_only=True) == []


def test_delete_user_clears_only_that_user(db):
    register(db, OS_A, BOB_OS_A)
    SQLiteMasteryRepository(db).upsert(MasteryRecord(OS_A, "u1/scheduling", 1.0))
    SQLiteProfileRepository(db).delete_user("alice")
    assert SQLiteConceptRepository(db).list(OS_A) == []
    assert len(SQLiteConceptRepository(db).list(BOB_OS_A)) == 1


def test_stage2_database_migrates_without_losing_history(tmp_path):
    path = tmp_path / "stage2.db"
    conn = sqlite3.connect(path)
    conn.executescript(V1_SCHEMA)
    profile = {"user_id": "web_1", "target_subject_code": "TCS 514", "student_type": "college"}
    conn.execute("INSERT INTO profiles VALUES (?, ?)", ("web_1", json.dumps(profile)))
    conn.execute("INSERT INTO mastery VALUES ('web_1', 'stack data structure', 0.5, 2, ?)", (NOW.isoformat(),))
    conn.execute("INSERT INTO session_state VALUES ('web_1', ?)", (json.dumps({"phase": "await_answer"}),))
    conn.commit()
    conn.close()

    db = SQLiteDatabase(path)
    ref = SubjectRef("web_1", "TCS 514")
    [record] = SQLiteMasteryRepository(db).for_subject(ref)
    assert (record.score, record.attempts, record.concept_id) == (0.5, 2, "adhoc/stack-data-structure")
    assert SQLiteSubjectStateRepository(db).load(ref) == {"phase": "choose_topic"}
    with sqlite3.connect(path) as check:
        assert current_version(check) == len(MIGRATIONS)
    SQLiteDatabase(path)  # re-opening is a no-op
