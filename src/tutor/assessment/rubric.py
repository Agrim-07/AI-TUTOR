"""Deterministic rubric logic: evidence checking and verdict rules (no model calls here).

SRP: the model only judges ideas; this module decides the verdict, so the rules are testable.
"""

from __future__ import annotations

import math
import re

from tutor.assessment.reply_intent import content_words
from tutor.domain.models import GradeResult, IdeaJudgement, Verdict

EVIDENCE_TOKEN_OVERLAP = 0.7
BETTER_FIT_MARGIN = 2  # shared content words by which a quote must fit another idea better to be moved there
FIT_TOLERANCE = 0.07  # a quote may be this much less similar to its idea than to its best-fitting idea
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


def quoted_verbatim(quote: str | None, answer: str) -> bool:
    """True if the quote is a run of consecutive words of the answer (case and punctuation ignored).

    Stricter than ``evidence_in_answer``: in a long answer, most short phrases share 70% of their words.
    """
    words = " ".join(_tokens(quote or ""))
    return bool(words) and f" {words} " in f" {' '.join(_tokens(answer))} "


def shared_words(a: str, b: str) -> int:
    """How many content words two texts have in common."""
    return len(content_words(a) & content_words(b))


def place_evidence(judgements: list[IdeaJudgement]) -> list[IdeaJudgement]:
    """Credit each quote to the idea it shows, not to the idea the model happened to attach it to.

    Example: "Register A will move to Register C" was credited as "the instruction set defines how the
    microprocessor performs operations", while "MOV moves data from one register to another" was marked
    missing. Credit moves only to an idea without credit that fits the quote clearly better (by
    BETTER_FIT_MARGIN content words); a paraphrase that shares no words with any idea stays where it is.
    Credit is moved, never added, so this cannot raise the number of ideas shown.
    """
    placed = list(judgements)
    for source, judgement in enumerate(judgements):
        if not judgement.present or not judgement.evidence:
            continue
        fit = [shared_words(judgement.evidence, j.idea) for j in placed]
        best = max((i for i, j in enumerate(placed) if not j.present), key=lambda i: fit[i], default=None)
        if best is not None and fit[best] >= fit[source] + BETTER_FIT_MARGIN:
            placed[best] = IdeaJudgement(placed[best].idea, True, judgement.evidence)
            placed[source] = IdeaJudgement(judgement.idea, False, None)
    return placed


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two embedding vectors (0 if either is all zeros)."""
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


def quote_fits(idea: str, similarity: dict[str, float]) -> bool:
    """Whether a quote supports this idea about as well as the rubric idea it fits best.

    The comparison is relative on purpose. A fixed similarity threshold was measured and rejected: it threw
    out good paraphrases, because everyday wording is often less similar to an idea than wrong but technical
    wording is (docs/GRADER_COMPARISON.md).
    """
    return similarity[idea] >= max(similarity.values()) - FIT_TOLERANCE


def verify_judgements(judgements: list[IdeaJudgement], answer: str) -> tuple[IdeaJudgement, ...]:
    """Drop 'present' claims the model could not back with a quote from the answer."""
    checked = []
    for judgement in judgements:
        supported = judgement.present and evidence_in_answer(judgement.evidence, answer)
        checked.append(IdeaJudgement(judgement.idea, supported, judgement.evidence if supported else None))
    return tuple(checked)


def decide_verdict(
    judgements: tuple[IdeaJudgement, ...], misconception: str | None, misconception_evidence: str | None = None
) -> GradeResult:
    """Apply the verdict rules: a named misconception or no ideas -> misunderstood; all ideas -> understood."""
    shown = sum(1 for j in judgements if j.present)
    if misconception or shown == 0:
        verdict = Verdict.MISUNDERSTOOD
    elif shown == len(judgements):
        verdict = Verdict.UNDERSTOOD
    else:
        verdict = Verdict.PARTLY
    return GradeResult(
        verdict=verdict,
        judgements=judgements,
        misconception=misconception or None,
        misconception_evidence=misconception_evidence if misconception else None,
    )


def mastery_score(result: GradeResult) -> float:
    """Fraction of required ideas shown, halved if a misconception was named."""
    if not result.judgements:
        return 0.0
    score = sum(1 for j in result.judgements if j.present) / len(result.judgements)
    return score / 2 if result.misconception else score
