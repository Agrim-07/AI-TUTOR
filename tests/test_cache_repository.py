from tutor.repositories.sqlite import SQLiteCacheRepository, SQLiteDatabase


def test_cache_expiry(tmp_path):
    now = [1000.0]
    cache = SQLiteCacheRepository(SQLiteDatabase(tmp_path / "db.sqlite"), clock=lambda: now[0])
    cache.put("verified", "stack", {"ok": True}, ttl_seconds=60)
    assert cache.get("verified", "stack") == {"ok": True}
    now[0] += 61
    assert cache.get("verified", "stack") is None
