"""Group near-identical questions across papers and years, keeping every occurrence for frequency.

Deterministic: normalized content words, Jaccard similarity, union-find. Instruction words that differ
between papers for the same question ('explain', 'with a neat diagram', 'briefly') are ignored.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

DUPLICATE_JACCARD = 0.7
_WORD = re.compile(r"[a-z0-9']+")
_IGNORED = frozenset(
    """a an the of to in on for and or is are be with its it this that what which how why when explain describe
    discuss define write short note notes briefly brief detail details suitable neat diagram diagrams example
    examples using use give state list mention elaborate illustrate compare contrast between any following
    marks mark question answer""".split()
)


def content_words(text: str) -> frozenset[str]:
    """Lower-cased words that carry the question's content."""
    return frozenset(w for w in _WORD.findall(text.lower()) if w not in _IGNORED and len(w) > 1)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Overlap of two word sets (0 when either is empty)."""
    return len(a & b) / len(a | b) if a and b else 0.0


def group_duplicates(items: Sequence[tuple[int, str]]) -> dict[int, int]:
    """Map each id to its group id: the smallest id among its near-duplicates (stable across reruns)."""
    words = {item_id: content_words(text) for item_id, text in items}
    parent = {item_id: item_id for item_id, _ in items}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ids = [item_id for item_id, _ in items]
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if jaccard(words[a], words[b]) >= DUPLICATE_JACCARD:
                root_a, root_b = find(a), find(b)
                if root_a != root_b:
                    parent[max(root_a, root_b)] = min(root_a, root_b)
    return {item_id: find(item_id) for item_id in ids}
