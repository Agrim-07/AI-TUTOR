from datetime import UTC, date, datetime, timedelta

from tutor.core.session import is_new_session, local_today, touch
from tutor.domain.models import UserSettings
from tutor.planning.planner import PlanTopic, build_plan

TODAY = date(2026, 12, 19)


def topic(key, weight, minutes=60, mastery=0.0, prereqs=(), attempted=False):
    return PlanTopic(key, "U", key, weight, minutes, tuple(prereqs), mastery, attempted)


def test_plan_fits_deadline_and_reserves_revision():
    plan = build_plan([topic(f"t{i}", 0.1) for i in range(5)], TODAY, TODAY + timedelta(days=10), 120)
    assert all(TODAY <= d.day < TODAY + timedelta(days=10) for d in plan.days)
    assert all(d.used() <= 120 for d in plan.days)
    assert any(i.kind == "revise" for d in plan.days for i in d.items)
    assert not plan.skipped


def test_tight_deadline_skims_or_skips_low_priority():
    topics = [topic("big", 0.6, 90), topic("mid", 0.3, 90), topic("tiny", 0.1, 90)]
    plan = build_plan(topics, TODAY, TODAY + timedelta(days=2), 100)
    learned = {i.topic_key: i.kind for d in plan.days for i in d.items}
    assert learned["big"] == "learn"
    assert "tiny" in plan.skipped or learned.get("tiny") == "skim"
    assert any("tight" in n or "skipped" in n for n in plan.notes)


def test_prerequisites_come_first_even_against_syllabus_order():
    topics = [topic("advanced", 0.5, prereqs=["basics"]), topic("basics", 0.5)]
    plan = build_plan(topics, TODAY, TODAY + timedelta(days=10), 300)
    order = [i.topic_key for d in plan.days for i in d.items if i.kind == "learn"]
    assert order.index("basics") < order.index("advanced")


def test_mastered_topics_are_not_replanned_and_weak_topics_are_revised_first():
    topics = [topic("known", 0.5, mastery=0.9), topic("weak", 0.2, mastery=0.3, attempted=True), topic("new", 0.3)]
    plan = build_plan(topics, TODAY, TODAY + timedelta(days=10), 120)
    assert plan.already_mastered == ["known"]
    revisions = [i.topic_key for d in plan.days for i in d.items if i.kind == "revise"]
    assert revisions[0] == "weak"


def test_exam_tomorrow_still_gives_one_day():
    plan = build_plan([topic("a", 1.0, 30)], TODAY, TODAY + timedelta(days=1), 60)
    assert len(plan.days) == 1


def test_large_topic_is_split_across_days():
    plan = build_plan([topic("huge", 1.0, 150)], TODAY, TODAY + timedelta(days=10), 60)
    parts = [i for d in plan.days for i in d.items if i.topic_key == "huge" and i.kind == "learn"]
    assert sum(i.minutes for i in parts) == 150 and len(parts) == 3


def test_session_boundary_uses_inactivity_threshold():
    settings = UserSettings("u", inactivity_minutes=30)
    start = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)
    assert touch(settings, start) and settings.session_no == 1
    assert not touch(settings, start + timedelta(minutes=29))
    assert touch(settings, start + timedelta(minutes=29 + 30))
    assert settings.session_no == 2


def test_per_user_inactivity_override():
    settings = UserSettings("u", inactivity_minutes=120, last_active_at=datetime(2026, 12, 19, 10, tzinfo=UTC))
    assert not is_new_session(settings, datetime(2026, 12, 19, 11, 30, tzinfo=UTC))


def test_local_today_respects_timezone():
    late_utc = datetime(2026, 12, 19, 20, 0, tzinfo=UTC)  # 01:30 on the 20th in India
    assert local_today(UserSettings("u"), late_utc) == date(2026, 12, 20)
    assert local_today(UserSettings("u", timezone="America/New_York"), late_utc) == date(2026, 12, 19)
    assert local_today(UserSettings("u", timezone="Not/AZone"), late_utc) == date(2026, 12, 20)  # safe default
