"""Match free text ('deadlocks', 'teach me LRU') to concepts of the ACTIVE subject only."""

from __future__ import annotations

import re

from tutor.domain.models import Concept

_WORD = re.compile(r"[a-z0-9+#]+")
_FILLER = frozenset("teach me about the a an of on in and explain what is are how to learn study topic please".split())
MATCH_THRESHOLD = 0.6


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _FILLER}


def score(query: str, concept: Concept) -> float:
    """Share of the query's words found in the concept's unit/topic/subtopic names."""
    wanted = _words(query)
    if not wanted:
        return 0.0
    names = _words(f"{concept.topic} {concept.subtopic}")
    stems = {w[:5] for w in names}
    return sum(1 for w in wanted if w in names or w[:5] in stems) / len(wanted)


def best_matches(query: str, concepts: list[Concept], limit: int = 3) -> list[tuple[float, Concept]]:
    """Highest-scoring concepts, best first (ties keep syllabus order)."""
    ranked = sorted(((score(query, c), i, c) for i, c in enumerate(concepts)), key=lambda x: (-x[0], x[1]))
    return [(s, c) for s, _, c in ranked[:limit] if s > 0]


def match(query: str, concepts: list[Concept]) -> Concept | None:
    """The best concept if it clears the threshold."""
    top = best_matches(query, concepts, 1)
    return top[0][1] if top and top[0][0] >= MATCH_THRESHOLD else None
