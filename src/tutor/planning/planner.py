"""Backwards-from-deadline study planner. Pure and deterministic (no model calls), so it is fast and testable.

Priority = weightage x (1 - mastery). When time is short, low-priority topics are skimmed or skipped
(and the plan says so); the final days are reserved for revision, weak topics first.
"""

from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

MASTERED = 0.8
WEAK = 0.5
REVISION_SHARE = 0.15
MIN_DAYS_FOR_REVISION = 3
SKIM_FRACTION = 3  # a skim takes a third of the full time
REVISE_MINUTES = 20


@dataclass(frozen=True)
class PlanTopic:
    """Planner input for one topic (aggregated from its concepts)."""

    key: str
    unit: str
    title: str
    weightage: float
    minutes: int
    prerequisites: tuple[str, ...] = ()
    mastery: float = 0.0
    attempted: bool = False

    @property
    def priority(self) -> float:
        """Exam value still to gain from this topic."""
        return self.weightage * (1 - self.mastery)

    @property
    def weak(self) -> bool:
        """Attempted but not yet understood."""
        return self.attempted and self.mastery < WEAK


@dataclass
class PlanItem:
    """One block of study."""

    topic_key: str
    title: str
    unit: str
    minutes: int
    kind: str  # learn | skim | revise


@dataclass
class PlanDay:
    """A calendar day of the plan."""

    day: date
    items: list[PlanItem] = field(default_factory=list)

    def used(self) -> int:
        """Minutes already planned on this day."""
        return sum(i.minutes for i in self.items)


@dataclass
class StudyPlan:
    """The plan plus what was left out and why."""

    days: list[PlanDay]
    skipped: list[str]
    already_mastered: list[str]
    notes: list[str]

    def to_dict(self) -> dict:
        """JSON-friendly form for storage and the web view."""
        data = asdict(self)
        for day in data["days"]:
            day["day"] = day["day"].isoformat()
        return data


def build_plan(topics: list[PlanTopic], today: date, deadline: date, daily_minutes: int) -> StudyPlan:
    """Build a day-by-day plan from today up to the day before the deadline."""
    days_total = max(1, (deadline - today).days)
    revision_days = max(1, round(days_total * REVISION_SHARE)) if days_total >= MIN_DAYS_FOR_REVISION else 0
    learning_days = days_total - revision_days
    mastered = [t.title for t in topics if t.mastery >= MASTERED]
    open_topics = [t for t in topics if t.mastery < MASTERED]
    chosen, skimmed, skipped = _select(open_topics, max(learning_days, 1) * daily_minutes)
    notes = _notes(days_total, revision_days, skimmed, skipped)
    ordered = _prerequisite_order([t for t in open_topics if t.key in chosen or t.key in skimmed])
    items = [
        PlanItem(t.key, t.title, t.unit, _minutes(t, t.key in skimmed), "skim" if t.key in skimmed else "learn")
        for t in ordered
    ]
    days = [PlanDay(today + timedelta(days=i)) for i in range(days_total)]
    _pack(items, days[: max(learning_days, 1)], daily_minutes)
    _plan_revision(open_topics, days[learning_days:] if revision_days else [], daily_minutes)
    return StudyPlan([d for d in days if d.items], [t.title for t in skipped], mastered, notes)


def _minutes(topic: PlanTopic, skim: bool) -> int:
    return max(10, topic.minutes // SKIM_FRACTION) if skim else topic.minutes


def _select(topics: list[PlanTopic], capacity: int) -> tuple[set[str], set[str], list[PlanTopic]]:
    """Greedy by priority: learn fully if it fits, else skim if that fits, else skip."""
    chosen: set[str] = set()
    skimmed: set[str] = set()
    skipped: list[PlanTopic] = []
    for topic in sorted(topics, key=lambda t: t.priority, reverse=True):
        if topic.minutes <= capacity:
            chosen.add(topic.key)
            capacity -= topic.minutes
        elif _minutes(topic, True) <= capacity:
            skimmed.add(topic.key)
            capacity -= _minutes(topic, True)
        else:
            skipped.append(topic)
    return chosen, skimmed, skipped


def _prerequisite_order(topics: list[PlanTopic]) -> list[PlanTopic]:
    """Syllabus order, except a topic always comes after its (selected) prerequisites."""
    position = {t.key: i for i, t in enumerate(topics)}
    pending = {t.key: {p for p in t.prerequisites if p in position} for t in topics}
    dependants: dict[str, list[str]] = {t.key: [] for t in topics}
    for key, prereqs in pending.items():
        for prereq in prereqs:
            dependants[prereq].append(key)
    ready = [position[k] for k, p in pending.items() if not p]
    heapq.heapify(ready)
    by_position = {i: t for t, i in ((t, position[t.key]) for t in topics)}
    ordered: list[PlanTopic] = []
    while ready:
        topic = by_position[heapq.heappop(ready)]
        ordered.append(topic)
        for dependant in dependants[topic.key]:
            pending[dependant].discard(topic.key)
            if not pending[dependant]:
                heapq.heappush(ready, position[dependant])
    leftover = [t for t in topics if t not in ordered]  # cycles from a noisy analysis: keep syllabus order
    return ordered + leftover


def _pack(items: list[PlanItem], days: list[PlanDay], daily_minutes: int) -> None:
    """Fill days in order, splitting a block across days when it does not fit."""
    day_index = 0
    for item in items:
        remaining = item.minutes
        while remaining > 0 and day_index < len(days):
            free = daily_minutes - days[day_index].used()
            if free <= 0:
                day_index += 1
                continue
            block = min(free, remaining)
            title = item.title if block == remaining == item.minutes else f"{item.title} (part)"
            days[day_index].items.append(PlanItem(item.topic_key, title, item.unit, block, item.kind))
            remaining -= block


def _plan_revision(topics: list[PlanTopic], days: list[PlanDay], daily_minutes: int) -> None:
    """Weak topics first, then highest weightage."""
    queue = sorted(topics, key=lambda t: (not t.weak, -t.weightage))
    index = 0
    for day in days:
        while queue and day.used() + REVISE_MINUTES <= daily_minutes:
            topic = queue[index % len(queue)]
            day.items.append(PlanItem(topic.key, topic.title, topic.unit, REVISE_MINUTES, "revise"))
            index += 1
            if index >= len(queue) * 2:
                break


def _notes(days_total: int, revision_days: int, skimmed: set[str], skipped: list[PlanTopic]) -> list[str]:
    notes = [f"{days_total} study day(s) before the exam; {revision_days} reserved for revision."]
    if skimmed:
        notes.append(f"Time is tight: {len(skimmed)} topic(s) are planned as quick skims.")
    if skipped:
        notes.append(f"{len(skipped)} lower-priority topic(s) do not fit and are skipped; see the list.")
    return notes
