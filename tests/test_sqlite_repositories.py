from tutor.domain.models import MasteryRecord, StudentType, UserProfile
from tutor.repositories.sqlite import (
    SQLiteCacheRepository,
    SQLiteDatabase,
    SQLiteMasteryRepository,
    SQLiteProfileRepository,
    SQLiteSessionStateRepository,
    SQLiteTraceRepository,
)


def test_profile_roundtrip_and_isolation(tmp_path):
    repo = SQLiteProfileRepository(SQLiteDatabase(tmp_path / "db.sqlite"))
    repo.save(
        UserProfile("alice", is_adult_confirmed=True, student_type=StudentType.COLLEGE, target_subject_code="TCS 514")
    )
    loaded = repo.get("alice")
    assert loaded.student_type is StudentType.COLLEGE
    assert loaded.target_subject_code == "TCS 514"
    assert repo.get("bob") is None


def test_delete_user_removes_everything(tmp_path):
    db = SQLiteDatabase(tmp_path / "db.sqlite")
    profiles, sessions = SQLiteProfileRepository(db), SQLiteSessionStateRepository(db)
    mastery, traces = SQLiteMasteryRepository(db), SQLiteTraceRepository(db)
    profiles.save(UserProfile("alice"))
    sessions.store("alice", {"phase": "x"})
    mastery.upsert(MasteryRecord("alice", "stacks", 0.5))
    traces.append("alice", "writer", "chunk", {})
    traces.append("bob", "writer", "chunk", {})
    profiles.delete_user("alice")
    assert profiles.get("alice") is None
    assert sessions.load("alice") == {}
    assert mastery.for_user("alice") == []
    assert traces.for_user("alice") == []
    assert len(traces.for_user("bob")) == 1


def test_mastery_upsert_overwrites(tmp_path):
    repo = SQLiteMasteryRepository(SQLiteDatabase(tmp_path / "db.sqlite"))
    repo.upsert(MasteryRecord("u", "t", 0.2, 1))
    repo.upsert(MasteryRecord("u", "t", 0.9, 2))
    [record] = repo.for_user("u")
    assert (record.score, record.attempts) == (0.9, 2)


def test_cache_expiry(tmp_path):
    now = [1000.0]
    cache = SQLiteCacheRepository(SQLiteDatabase(tmp_path / "db.sqlite"), clock=lambda: now[0])
    cache.put("verified", "stack", {"ok": True}, ttl_seconds=60)
    assert cache.get("verified", "stack") == {"ok": True}
    now[0] += 61
    assert cache.get("verified", "stack") is None
