"""Profile interview: asks only what matters, skipping questions that don't apply."""

from __future__ import annotations

import re
from calendar import monthrange
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

from tutor.domain.models import StudentType, UserProfile

SUBJECT_CODE_PATTERN = re.compile(r"^[A-Za-z]{2,6}\s?-?\d{2,4}[A-Za-z]?$")
URGENT_DAYS = 2
MAX_DEADLINE_YEARS = 10  # the planner lays out every day up to the exam
RELATIVE_DEADLINE = re.compile(r"(?:(?:in )?(?:(\d{1,3}) ?|(an?|one) )|next )(day|week|month|year)s?")
DEADLINE_HINT = "a date like 2027-01-15, or a time from today like 'in 10 days', '3 weeks', '2 months' or 'next year'"


class AnswerError(ValueError):
    """Raised when an answer cannot be parsed; the message is shown to the user."""


@dataclass(frozen=True)
class ProfileQuestion:
    """One interview step: prompt, applicability rule and answer parser."""

    key: str
    prompt: str
    applies: Callable[[UserProfile], bool]
    apply_answer: Callable[[UserProfile, str], None]


def _always(_: UserProfile) -> bool:
    return True


def _is_college(p: UserProfile) -> bool:
    return p.student_type is StudentType.COLLEGE


def _is_exam(p: UserProfile) -> bool:
    return p.student_type is StudentType.EXAM


def days_left(p: UserProfile, today: date | None = None) -> int | None:
    """Days until the deadline, or None if unknown."""
    if not p.deadline:
        return None
    return (date.fromisoformat(p.deadline) - (today or date.today())).days


def _not_urgent(p: UserProfile) -> bool:
    remaining = days_left(p)
    return remaining is None or remaining > URGENT_DAYS


def _set_adult(p: UserProfile, answer: str) -> None:
    if answer.strip().lower() not in {"yes", "y", "i am 18+", "18+"}:
        raise AnswerError("This tutor is for learners aged 18 and over. Please reply 'yes' to confirm you are 18+.")
    p.is_adult_confirmed = True


def _set_student_type(p: UserProfile, answer: str) -> None:
    text = answer.strip().lower()
    if text in {"1", "college", "student", "college student"} or "college" in text:
        p.student_type = StudentType.COLLEGE
    elif text in {"2", "exam", "aspirant"} or "exam" in text:
        p.student_type = StudentType.EXAM
    else:
        raise AnswerError("Please reply 1 (college student) or 2 (competitive-exam aspirant).")


def _set_course(p: UserProfile, answer: str) -> None:
    p.course = _require_text(answer, 120)


def _set_subject_code(p: UserProfile, answer: str) -> None:
    code = " ".join(answer.strip().upper().split())
    if not SUBJECT_CODE_PATTERN.match(code):
        raise AnswerError("Subjects are identified by code, e.g. 'TCS 514'. Please type the subject code.")
    p.target_subject_code = code


def _set_exam(p: UserProfile, answer: str) -> None:
    p.exam = _require_text(answer, 80)


def _set_goal(p: UserProfile, answer: str) -> None:
    p.goal = _require_text(answer, 200)


def _add_months(base: date, months: int) -> date:
    """The same day ``months`` later, or the last day of a shorter month (31 Jan + 1 month = 28/29 Feb)."""
    years, month_index = divmod(base.month - 1 + months, 12)
    year, month = base.year + years, month_index + 1
    return date(year, month, min(base.day, monthrange(year, month)[1]))


def parse_deadline(answer: str, today: date | None = None) -> date:
    """Turn an answer into a date: 'YYYY-MM-DD', 'today', 'tomorrow', or a time from today.

    A time from today is 'in 10 days', '3 weeks', 'in a month', '1 year' or 'next year' (one year from today).
    """
    text = " ".join(answer.lower().split()).rstrip(".!")
    base = today or date.today()
    if text in {"today", "tomorrow"}:
        return base + timedelta(days=0 if text == "today" else 1)
    if match := RELATIVE_DEADLINE.fullmatch(text):
        amount, unit = match.group(1) or match.group(2) or "1", match.group(3)
        count = int(amount) if amount.isdecimal() else 1  # 'a', 'an', 'one' and 'next' all mean 1
        if unit in ("day", "week"):
            parsed = base + timedelta(days=count * (7 if unit == "week" else 1))
        else:
            parsed = _add_months(base, count * (12 if unit == "year" else 1))
    else:
        try:
            parsed = date.fromisoformat(text)
        except ValueError as exc:
            raise AnswerError(f"Please give {DEADLINE_HINT}.") from exc
    if parsed < base:
        raise AnswerError("That date is in the past. When is your exam?")
    if parsed.year - base.year > MAX_DEADLINE_YEARS:
        raise AnswerError(f"That is more than {MAX_DEADLINE_YEARS} years away. Please check the date of your exam.")
    return parsed


def _set_deadline(p: UserProfile, answer: str) -> None:
    p.deadline = parse_deadline(answer).isoformat()


def _set_minutes(p: UserProfile, answer: str) -> None:
    match = re.search(r"\d+(\.\d+)?", answer)
    if not match:
        raise AnswerError("Please give a number, e.g. '90' minutes or '2 hours'.")
    value = float(match.group())
    minutes = int(value * 60) if "hour" in answer.lower() or "hr" in answer.lower() else int(value)
    if not 10 <= minutes <= 720:
        raise AnswerError("Please give between 10 minutes and 12 hours per day.")
    p.daily_minutes = minutes


def _set_prior(p: UserProfile, answer: str) -> None:
    p.prior_knowledge = _require_text(answer, 200)


def _require_text(answer: str, max_len: int) -> str:
    text = answer.strip()
    if not text:
        raise AnswerError("Please type an answer.")
    return text[:max_len]


QUESTIONS: tuple[ProfileQuestion, ...] = (
    ProfileQuestion("adult", "First, please confirm you are 18 or older (yes/no).", _always, _set_adult),
    ProfileQuestion(
        "student_type",
        "Are you (1) a college student or (2) preparing for a competitive exam like GATE, SSC CGL or CAT?",
        _always,
        _set_student_type,
    ),
    ProfileQuestion(
        "course", "Which course and year/semester? (e.g. B.Tech CSE, semester 5)", _is_college, _set_course
    ),
    ProfileQuestion(
        "subject_code", "Which subject code do you want to study? (e.g. TCS 514)", _is_college, _set_subject_code
    ),
    ProfileQuestion("exam", "Which exam and stage? (e.g. GATE CSE)", _is_exam, _set_exam),
    ProfileQuestion("deadline", f"When is the exam? ({DEADLINE_HINT})", _always, _set_deadline),
    ProfileQuestion(
        "goal", "What's your goal? (e.g. just pass, score 8+ CGPA, top rank, real understanding)", _always, _set_goal
    ),
    ProfileQuestion("minutes", "How much time can you study per day? (e.g. 90 minutes)", _always, _set_minutes),
    ProfileQuestion(
        "prior",
        "How familiar are you with this subject already? (none / some basics / fairly confident)",
        _not_urgent,
        _set_prior,
    ),
)


class ProfileFlow:
    """Walks the user through QUESTIONS; state is just the set of answered keys."""

    def __init__(self, questions: tuple[ProfileQuestion, ...] = QUESTIONS) -> None:
        self._questions = questions

    def next_question(self, profile: UserProfile, answered: set[str]) -> ProfileQuestion | None:
        """Return the next applicable unanswered question, or None when the profile is complete."""
        for question in self._questions:
            if question.key not in answered and question.applies(profile):
                return question
        return None

    def answer(self, profile: UserProfile, answered: set[str], text: str) -> ProfileQuestion | None:
        """Apply an answer to the current question (raises AnswerError) and return the next question."""
        current = self.next_question(profile, answered)
        if current is None:
            return None
        current.apply_answer(profile, text)
        answered.add(current.key)
        return self.next_question(profile, answered)
