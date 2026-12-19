"""Deterministic rubric logic: evidence checking and verdict rules (no model calls here).

SRP: the model only judges ideas; this module decides the verdict, so the rules are testable.
"""

from __future__ import annotations

import re

from tutor.domain.models import GradeResult, IdeaJudgement, Verdict

EVIDENCE_TOKEN_OVERLAP = 0.7
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def evidence_in_answer(evidence: str | None, answer: str) -> bool:
    """Return True if the quoted evidence really comes from the student's answer.

    Small models paraphrase their quotes slightly, so we accept a high token overlap
    instead of an exact substring; an empty quote never counts.
    """
    quote = _tokens(evidence or "")
    if not quote:
        return False
    answer_tokens = set(_tokens(answer))
    hits = sum(1 for token in quote if token in answer_tokens)
    return hits / len(quote) >= EVIDENCE_TOKEN_OVERLAP


def verify_judgements(judgements: list[IdeaJudgement], answer: str) -> tuple[IdeaJudgement, ...]:
    """Drop 'present' claims the model could not back with a quote from the answer."""
    checked = []
    for judgement in judgements:
        supported = judgement.present and evidence_in_answer(judgement.evidence, answer)
        checked.append(IdeaJudgement(judgement.idea, supported, judgement.evidence if supported else None))
    return tuple(checked)


def decide_verdict(judgements: tuple[IdeaJudgement, ...], misconception: str | None) -> GradeResult:
    """Apply the verdict rules: a named misconception or no ideas -> misunderstood; all ideas -> understood."""
    shown = sum(1 for j in judgements if j.present)
    if misconception or shown == 0:
        verdict = Verdict.MISUNDERSTOOD
    elif shown == len(judgements):
        verdict = Verdict.UNDERSTOOD
    else:
        verdict = Verdict.PARTLY
    return GradeResult(verdict=verdict, judgements=judgements, misconception=misconception or None)


def mastery_score(result: GradeResult) -> float:
    """Fraction of required ideas shown, halved if a misconception was named."""
    if not result.judgements:
        return 0.0
    score = sum(1 for j in result.judgements if j.present) / len(result.judgements)
    return score / 2 if result.misconception else score
