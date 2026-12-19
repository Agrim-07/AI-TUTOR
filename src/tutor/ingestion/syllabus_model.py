"""Parsed-syllabus value objects and their conversion to concepts."""

from __future__ import annotations

from dataclasses import dataclass, field

from tutor.domain.models import Concept, ConceptOrigin, slugify


@dataclass
class ParsedTopic:
    """A topic with optional subtopics."""

    title: str
    subtopics: list[str] = field(default_factory=list)


@dataclass
class ParsedUnit:
    """A unit/module; weight_hint is hours, lectures or marks if the syllabus states them."""

    title: str
    topics: list[ParsedTopic] = field(default_factory=list)
    weight_hint: float | None = None


@dataclass
class ParsedSyllabus:
    """Structure extracted from a syllabus or exam config."""

    units: list[ParsedUnit]
    references: list[str] = field(default_factory=list)
    title: str = ""

    def topic_count(self) -> int:
        """Number of topics across units."""
        return sum(len(u.topics) for u in self.units)


def to_concepts(syllabus: ParsedSyllabus, origin: ConceptOrigin = ConceptOrigin.OFFICIAL) -> list[Concept]:
    """One concept per subtopic (or per topic without subtopics), with normalized unit weightage."""
    weights = _unit_weights(syllabus.units)
    concepts: list[Concept] = []
    for unit, weight in zip(syllabus.units, weights, strict=True):
        leaves = [(t, s) for t in unit.topics for s in (t.subtopics or [""])]
        for topic, subtopic in leaves:
            parts = [slugify(unit.title), slugify(topic.title)] + ([slugify(subtopic)] if subtopic else [])
            concepts.append(
                Concept(
                    concept_id="/".join(parts),
                    unit=unit.title,
                    topic=topic.title,
                    subtopic=subtopic,
                    origin=origin,
                    weightage=round(weight / len(leaves), 6) if leaves else 0.0,
                )
            )
    return _dedupe_ids(concepts)


def _unit_weights(units: list[ParsedUnit]) -> list[float]:
    """Use stated hours/marks when every unit has them; otherwise weight units equally."""
    if units and all(u.weight_hint for u in units):
        total = sum(u.weight_hint for u in units)  # type: ignore[misc]
        return [u.weight_hint / total for u in units]  # type: ignore[operator]
    return [1 / len(units)] * len(units) if units else []


def _dedupe_ids(concepts: list[Concept]) -> list[Concept]:
    seen: dict[str, int] = {}
    unique = []
    for concept in concepts:
        count = seen.get(concept.concept_id, 0)
        seen[concept.concept_id] = count + 1
        if count:
            concept = Concept(**{**concept.__dict__, "concept_id": f"{concept.concept_id}-{count + 1}"})
        unique.append(concept)
    return unique
