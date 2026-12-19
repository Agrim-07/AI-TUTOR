"""Grounding checks: a check question and its rubric must come only from the taught chunk.

Small local models often drift to related-but-untaught material (e.g. asking about
Round-Robin after a chunk that only taught FCFS). These cheap lexical checks catch that.
"""

from __future__ import annotations

import re

from tutor.domain.models import CheckQuestion, ConceptRubric

IDEA_OVERLAP_MIN = 0.5
IDEA_MIN_WORDS = 4
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")
_STOPWORDS = frozenset(
    (
        "the a an and or of to in on for with is are was were be been it its this that these those as by at "
        "from would will can could should may might each other than then so if what which who how why when "
        "does do into about more most less same their there they them your you not no all any"
    ).split()
)
_TERM = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z]*|[A-Z][a-z]+(?:-[A-Z][a-z]+)+)\b")


def _content_words(text: str) -> set[str]:
    return {w.lower().strip("'-") for w in _WORD.findall(text) if w.lower() not in _STOPWORDS and len(w) > 2}


def _stem(word: str) -> str:
    return word[:5]


def idea_is_grounded(idea: str, chunk: str) -> bool:
    """Return True if most content words of a rubric idea appear (by stem) in the chunk."""
    words = _content_words(idea)
    if not words:
        return False
    chunk_stems = {_stem(w) for w in _content_words(chunk)}
    return sum(1 for w in words if _stem(w) in chunk_stems) / len(words) >= IDEA_OVERLAP_MIN


def untaught_terms(question: str, chunk: str) -> list[str]:
    """Return named terms/acronyms in the question (e.g. 'Round-Robin', 'RR') that the chunk never mentions."""
    lowered_chunk = chunk.lower()
    return [t for t in dict.fromkeys(_TERM.findall(question)) if t.lower() not in lowered_chunk]


def grounding_problems(question: CheckQuestion, chunk: str) -> list[str]:
    """List reasons the question is not grounded in the chunk (empty list = grounded)."""
    problems = [f"question mentions untaught term '{t}'" for t in untaught_terms(question.prompt, chunk)]
    problems += [
        f"rubric idea is a bare label, write it as a full statement: '{idea}'"
        for idea in question.rubric.required_ideas
        if len(idea.split()) < IDEA_MIN_WORDS
    ]
    problems += [
        f"rubric idea not in chunk: '{idea}'"
        for idea in question.rubric.required_ideas
        if not idea_is_grounded(idea, chunk)
    ]
    return problems


def fallback_question(question_id: str, chunk: str) -> CheckQuestion:
    """Build a safe explain-it-back question whose single rubric idea is the chunk's opening (core) sentence."""
    paragraphs = [p.strip() for p in chunk.split("\n") if len(p.strip()) > 40]
    ideas = (_first_sentence(paragraphs[0] if paragraphs else chunk),)
    return CheckQuestion(
        question_id=question_id,
        kind="short",
        prompt="In your own words, explain the main idea of what you just read, and give an example of your own.",
        rubric=ConceptRubric(required_ideas=ideas),
    )


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
