from datetime import date, timedelta

import pytest

from tutor.domain.models import UserProfile
from tutor.profile.flow import QUESTIONS, AnswerError, ProfileFlow, parse_deadline

TODAY = date(2026, 12, 19)


def run(answers):
    flow, profile, answered = ProfileFlow(), UserProfile("u"), set()
    asked = []
    for text in answers:
        asked.append(flow.next_question(profile, answered).key)
        flow.answer(profile, answered, text)
    return profile, asked, flow.next_question(profile, answered)


def test_college_path_asks_subject_code_not_exam():
    future = (date.today() + timedelta(days=30)).isoformat()
    profile, asked, nxt = run(["yes", "1", "B.Tech CSE sem 5", "tcs514", future, "8+ CGPA", "90", "some basics"])
    assert "exam" not in asked
    assert profile.target_subject_code == "TCS514"
    assert profile.daily_minutes == 90
    assert nxt is None


def test_urgent_exam_skips_prior_knowledge():
    profile, asked, nxt = run(["yes", "2", "GATE CSE", "in 2 days", "pass", "3 hours"])
    assert "prior" not in asked
    assert profile.daily_minutes == 180
    assert nxt is None


def test_minor_is_refused():
    flow, profile = ProfileFlow(), UserProfile("u")
    with pytest.raises(AnswerError):
        flow.answer(profile, set(), "no")
    assert profile.is_adult_confirmed is False


def test_subject_must_be_a_code_not_a_name():
    flow, profile, answered = ProfileFlow(), UserProfile("u"), set()
    for text in ["yes", "college", "MCA year 1"]:
        flow.answer(profile, answered, text)
    with pytest.raises(AnswerError):
        flow.answer(profile, answered, "Operating Systems")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in 10 days", TODAY + timedelta(days=10)),
        ("2 weeks", TODAY + timedelta(days=14)),
        ("tomorrow", TODAY + timedelta(days=1)),
        ("2027-01-15", date(2027, 1, 15)),
        ("in 3 weeks", TODAY + timedelta(days=21)),
        ("in a week", TODAY + timedelta(days=7)),
    ],
)
def test_parse_deadline(text, expected):
    assert parse_deadline(text, today=TODAY) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in 2 months", date(2027, 2, 20)),
        ("in a month", date(2027, 1, 20)),
        ("next month", date(2027, 1, 20)),
        ("1 year", date(2027, 12, 20)),
        ("In 1 Year.", date(2027, 12, 20)),
        ("next year", date(2027, 12, 20)),
        ("in a year", date(2027, 12, 20)),
        ("2 years", date(2028, 12, 20)),
        ("in 18 months", date(2028, 6, 20)),
    ],
)
def test_months_and_years_become_a_date(text, expected):
    assert parse_deadline(text, today=date(2026, 12, 20)) == expected


def test_a_shorter_month_uses_its_last_day():
    assert parse_deadline("in 1 month", today=date(2027, 1, 31)) == date(2027, 2, 28)
    assert parse_deadline("1 year", today=date(2028, 2, 29)) == date(2029, 2, 28)


@pytest.mark.parametrize("text", ["soon", "in months", "in next year", "a", "999 years", "9999-12-31"])
def test_unusable_deadlines_are_refused(text):
    with pytest.raises(AnswerError):
        parse_deadline(text, today=TODAY)


def test_the_question_and_the_error_both_show_the_accepted_forms():
    prompt = next(q.prompt for q in QUESTIONS if q.key == "deadline")
    with pytest.raises(AnswerError) as error:
        parse_deadline("soon", today=TODAY)
    for text in (prompt, str(error.value)):
        assert "2027-01-15" in text and "2 months" in text and "next year" in text


def test_past_deadline_rejected():
    with pytest.raises(AnswerError):
        parse_deadline("2020-01-01", today=TODAY)
