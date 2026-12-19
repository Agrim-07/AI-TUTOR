"""P05 memory layers: pure rules, no I/O (easy to test and to explain to a judge).

Rules (from the scope addendum):
- A layer is set or changed only on at least 2 INDEPENDENT answers: different questions, at least
  INDEPENDENT_GAP apart (a quick retry right after a re-teach is not independent evidence).
- A correct answer with wrong reasoning does not count as understanding (signal 0, not +1).
- Layers move both ways; every decision returns a human-readable reason that is logged.
- Hysteresis: after a change, two NEW independent answers are needed before the next change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from tutor.domain.models import Attempt, MemoryLayer, Verdict

INDEPENDENT_GAP = timedelta(minutes=30)
MIN_INDEPENDENT = 2

STRONG, WEAK, WRONG = 1, 0, -1
_SIGNAL_TEXT = {STRONG: "understood", WEAK: "partial", WRONG: "not understood"}
_TARGET = {
    (STRONG, STRONG): MemoryLayer.A,
    (STRONG, WEAK): MemoryLayer.B,
    (WEAK, WEAK): MemoryLayer.B,
    (STRONG, WRONG): MemoryLayer.C,
    (WEAK, WRONG): MemoryLayer.C,
    (WRONG, WRONG): MemoryLayer.D,
}


@dataclass(frozen=True)
class Evidence:
    """One independent answer reduced to a signal."""

    signal: int
    at: datetime
    note: str


@dataclass(frozen=True)
class LayerDecision:
    """Outcome of an assessment; `changed` tells the caller to log a layer move."""

    layer: MemoryLayer
    reason: str
    changed: bool
    independent_count: int


def signal(attempt: Attempt) -> tuple[int, str]:
    """Reduce an attempt to +1/0/-1 with a note. 'I don't know' (no verdict) counts as not understood."""
    if attempt.verdict is Verdict.UNDERSTOOD:
        if attempt.reasoning_ok is False:
            return WEAK, "correct conclusion but flawed reasoning (not counted as understanding)"
        return STRONG, "understood"
    if attempt.verdict is Verdict.PARTLY:
        return WEAK, "partly understood"
    if attempt.verdict is None:
        return WRONG, "said they did not know"
    return WRONG, "misunderstood"


def independent_evidence(attempts: list[Attempt], gap: timedelta = INDEPENDENT_GAP) -> list[Evidence]:
    """Keep the first answer of each independent window (new question AND at least `gap` later)."""
    kept: list[Evidence] = []
    last_question = ""
    for attempt in sorted(attempts, key=lambda a: a.created_at):
        normalized = " ".join(attempt.question.lower().split())
        if kept and (normalized == last_question or attempt.created_at - kept[-1].at < gap):
            continue
        value, note = signal(attempt)
        kept.append(Evidence(value, attempt.created_at, note))
        last_question = normalized
    return kept


def assess(current: MemoryLayer, layer_since: int, attempts: list[Attempt]) -> LayerDecision:
    """Decide the memory layer from the answer history."""
    evidence = independent_evidence(attempts)
    count = len(evidence)
    if count < MIN_INDEPENDENT:
        return LayerDecision(current, f"{count} independent answer(s) so far; {MIN_INDEPENDENT} needed", False, count)
    newer, older = evidence[-1], evidence[-2]
    target = _TARGET[tuple(sorted((newer.signal, older.signal), reverse=True))]
    basis = (
        f"last two independent answers: {older.note} ({older.at:%d %b %H:%M}), {newer.note} ({newer.at:%d %b %H:%M})"
    )
    if target is current:
        return LayerDecision(current, f"stays {current.value}; {basis}", False, count)
    if current is not MemoryLayer.UNKNOWN and count - layer_since < MIN_INDEPENDENT:
        return LayerDecision(
            current,
            f"stays {current.value} until 2 new independent answers (evidence points to {target.value})",
            False,
            count,
        )
    return LayerDecision(target, f"{current.value} -> {target.value}; {basis}", True, count)
