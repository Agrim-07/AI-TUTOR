"""Slow-mode deep analysis of a syllabus, run as a background job after upload.

Produces per-topic depth, estimated study minutes and prerequisites, persists them on the
concepts and as an 'analysis' artifact. During chat, agents only READ this saved analysis.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from tutor.domain.models import Concept, SubjectRef, slugify
from tutor.llm.base import ChatMessage, LLMError, LLMProvider, Role
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import Job, ModelRouter
from tutor.repositories.base import ArtifactRepository, ConceptRepository
from tutor.teaching.prompts import UNTRUSTED_NOTE

logger = logging.getLogger(__name__)

ANALYSIS_KIND = "analysis"
DEPTHS = ("basic", "intermediate", "advanced")
DEFAULT_MINUTES = {"basic": 30, "intermediate": 45, "advanced": 60}
MIN_MINUTES, MAX_MINUTES = 10, 180

ANALYSIS_SYSTEM = (
    "You are an experienced professor planning study time. For each topic of ONE unit, give the required "
    "depth (basic, intermediate or advanced), the minutes a typical student needs to learn it (10-180), and "
    "which topics from the given list must be learned first. Use only topic names from the lists. "
    'Reply with JSON only: {"topics": [{"title": "...", "depth": "...", "minutes": 40, '
    '"prerequisites": ["..."]}]}. ' + UNTRUSTED_NOTE
)


def topic_key(concept: Concept) -> str:
    """Stable id of the topic a concept belongs to."""
    return f"{slugify(concept.unit)}/{slugify(concept.topic)}"


class DeepAnalyzer:
    """Runs the per-unit analysis with the strong model and saves results."""

    def __init__(
        self, llm: LLMProvider, router: ModelRouter, concepts: ConceptRepository, artifacts: ArtifactRepository
    ) -> None:
        self._llm = llm
        self._router = router
        self._concepts = concepts
        self._artifacts = artifacts

    async def run(self, ref: SubjectRef) -> dict[str, Any]:
        """Analyse every unit; a failed unit gets safe defaults instead of aborting the job."""
        try:
            return await self._run(ref)
        except Exception:
            self._artifacts.save(ref, ANALYSIS_KIND, {"status": "failed", "finished_at": _now()})
            raise

    async def _run(self, ref: SubjectRef) -> dict[str, Any]:
        concepts = self._concepts.list(ref)
        units = _group_by_unit(concepts)
        status: dict[str, Any] = {"status": "running", "started_at": _now(), "units_done": 0, "units": len(units)}
        self._artifacts.save(ref, ANALYSIS_KIND, status)
        results: dict[str, dict[str, Any]] = {}
        earlier_titles: list[str] = []
        for unit, topics in units.items():
            results.update(await self._analyse_unit(unit, topics, earlier_titles))
            earlier_titles.extend(topics)
            status["units_done"] += 1
            self._artifacts.save(ref, ANALYSIS_KIND, status)
        self._concepts.upsert_many(ref, _apply(concepts, results))
        status.update(
            status="done", finished_at=_now(), topics=results, model=self._router.model_for(Job.DEEP_ANALYSIS)
        )
        self._artifacts.save(ref, ANALYSIS_KIND, status)
        return status

    async def _analyse_unit(
        self, unit: str, topics: OrderedDict[str, str], earlier: list[str]
    ) -> dict[str, dict[str, Any]]:
        titles = list(topics)
        prompt = (
            f"Unit: {unit}\nTopics in this unit:\n"
            + "\n".join(f"- {t}" for t in titles)
            + "\nTopics from earlier units (may be prerequisites):\n"
            + "\n".join(f"- {t}" for t in earlier[-40:])
        )
        messages = [ChatMessage(Role.SYSTEM, ANALYSIS_SYSTEM), ChatMessage(Role.USER, prompt)]
        try:
            raw = await self._llm.complete(self._router.model_for(Job.DEEP_ANALYSIS), messages, json_mode=True)
            items = extract_json_object(raw).get("topics", [])
        except (LLMError, ModelOutputError):
            logger.warning("deep analysis failed for a unit; using defaults")
            items = []
        known = {t.lower(): t for t in [*titles, *earlier]}
        parsed = {str(i.get("title", "")).lower(): i for i in items if isinstance(i, dict)}
        return {topics[t]: _topic_result(parsed.get(t.lower(), {}), known, t) for t in titles}


def _topic_result(item: dict[str, Any], known: dict[str, str], title: str) -> dict[str, Any]:
    depth = str(item.get("depth", "")).lower()
    depth = depth if depth in DEPTHS else "intermediate"
    try:
        minutes = int(item.get("minutes", DEFAULT_MINUTES[depth]))
    except (TypeError, ValueError):
        minutes = DEFAULT_MINUTES[depth]
    prereqs = [known[p.lower()] for p in map(str, item.get("prerequisites", [])) if p.lower() in known]
    return {
        "title": title,
        "depth": depth,
        "minutes": max(MIN_MINUTES, min(MAX_MINUTES, minutes)),
        "prerequisites": [p for p in prereqs if p.lower() != title.lower()],
        "from_model": bool(item),
    }


def _group_by_unit(concepts: list[Concept]) -> OrderedDict[str, OrderedDict[str, str]]:
    """Unit -> (topic title -> topic key), in syllabus order."""
    units: OrderedDict[str, OrderedDict[str, str]] = OrderedDict()
    for concept in concepts:
        units.setdefault(concept.unit, OrderedDict()).setdefault(concept.topic, topic_key(concept))
    return units


def _apply(concepts: list[Concept], results: dict[str, dict[str, Any]]) -> list[Concept]:
    """Copy topic-level results onto each concept, splitting minutes across the topic's concepts."""
    title_to_key = {r["title"].lower(): key for key, r in results.items()}
    per_topic: dict[str, int] = {}
    for concept in concepts:
        per_topic[topic_key(concept)] = per_topic.get(topic_key(concept), 0) + 1
    updated = []
    for concept in concepts:
        result = results.get(topic_key(concept))
        if result is None:
            updated.append(concept)
            continue
        prereq_keys = tuple(title_to_key[p.lower()] for p in result["prerequisites"] if p.lower() in title_to_key)
        minutes = max(5, round(result["minutes"] / per_topic[topic_key(concept)]))
        updated.append(replace(concept, depth=result["depth"], est_minutes=minutes, prerequisites=prereq_keys))
    return updated


def _now() -> str:
    return datetime.now(UTC).isoformat()
