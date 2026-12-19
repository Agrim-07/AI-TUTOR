"""Knowledge map per subject: unit > topic > subtopic > concept, with progress AND memory layer.

Progress (what was covered) and memory layer (what is retained) are shown separately on purpose:
being taught a concept is not the same as understanding it.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from tutor.domain.models import Concept, ConceptOrigin, MasteryRecord, MemoryLayer, ProgressStatus


def build_map(concepts: list[Concept], mastery: list[MasteryRecord]) -> dict[str, Any]:
    """Return a JSON-friendly tree plus per-subject counts."""
    by_id = {m.concept_id: m for m in mastery}
    units: OrderedDict[str, OrderedDict[str, list[dict[str, Any]]]] = OrderedDict()
    ordered = sorted(concepts, key=lambda c: c.origin is ConceptOrigin.LEARNER_REQUEST)  # stable: syllabus first
    for concept in ordered:
        record = by_id.get(concept.concept_id)
        units.setdefault(concept.unit, OrderedDict()).setdefault(concept.topic, []).append(
            {
                "concept_id": concept.concept_id,
                "title": concept.title,
                "subtopic": concept.subtopic,
                "origin": concept.origin.value,
                "progress": (record.progress if record else ProgressStatus.NOT_STARTED).value,
                "layer": (record.layer if record else MemoryLayer.UNKNOWN).value,
                "score": round(record.score, 2) if record else None,
            }
        )
    tree = [
        {"unit": unit, "topics": [{"topic": topic, "concepts": items} for topic, items in topics.items()]}
        for unit, topics in units.items()
    ]
    return {"units": tree, "counts": _counts(concepts, by_id)}


def _counts(concepts: list[Concept], by_id: dict[str, MasteryRecord]) -> dict[str, int]:
    counts = {status.value: 0 for status in ProgressStatus} | {layer.value: 0 for layer in MemoryLayer}
    ordered = sorted(concepts, key=lambda c: c.origin is ConceptOrigin.LEARNER_REQUEST)  # stable: syllabus first
    for concept in ordered:
        record = by_id.get(concept.concept_id)
        counts[(record.progress if record else ProgressStatus.NOT_STARTED).value] += 1
        counts[(record.layer if record else MemoryLayer.UNKNOWN).value] += 1
    counts["total"] = len(concepts)
    return counts


def map_as_text(tree: dict[str, Any], max_units: int = 12) -> str:
    """Compact chat rendering (Telegram/web fallback)."""
    counts = tree["counts"]
    lines = [
        f"{counts['total']} concepts: {counts['taught'] + counts['practised']} covered, "
        f"{counts[MemoryLayer.A.value]} retained consistently (layer A)."
    ]
    for unit in tree["units"][:max_units]:
        concepts = [c for t in unit["topics"] for c in t["concepts"]]
        covered = sum(c["progress"] != ProgressStatus.NOT_STARTED.value for c in concepts)
        lines.append(f"• {unit['unit']}: {covered}/{len(concepts)} covered")
    return "\n".join(lines)
