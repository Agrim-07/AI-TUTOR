"""Curriculum implementations. Both read the combined scope (official + taught-in-class) from storage."""

from __future__ import annotations

from collections import OrderedDict

from tutor.curriculum.base import Curriculum, MarkingPattern
from tutor.curriculum.exam_config import ExamConfig
from tutor.domain.models import Concept, ConceptOrigin, SubjectRef, Topic, TopicOrigin, slugify
from tutor.repositories.base import ConceptRepository

DEFAULT_COLLEGE_PATTERN = MarkingPattern(
    description="University theory exam with 2-, 5- and 10-mark questions.", mark_bands=(2, 5, 10)
)


def _topics_from_concepts(concepts: list[Concept]) -> list[Topic]:
    """Group concepts back into topics (topic origin is official unless every concept is taught-in-class)."""
    grouped: OrderedDict[tuple[str, str], list[Concept]] = OrderedDict()
    for concept in concepts:
        if concept.origin is ConceptOrigin.LEARNER_REQUEST:
            continue  # outside the syllabus scope
        grouped.setdefault((concept.unit, concept.topic), []).append(concept)
    topics = []
    for (unit, title), members in grouped.items():
        in_class = all(c.origin is ConceptOrigin.TAUGHT_IN_CLASS for c in members)
        topics.append(
            Topic(
                topic_id=f"{slugify(unit)}/{slugify(title)}",
                unit=unit,
                title=title,
                origin=TopicOrigin.TAUGHT_IN_CLASS if in_class else TopicOrigin.OFFICIAL,
                subtopics=tuple(c.subtopic for c in members if c.subtopic),
                weightage=sum(c.weightage for c in members),
            )
        )
    return topics


class CollegeSubjectCurriculum(Curriculum):
    """A college subject, identified by SUBJECT CODE (never by name)."""

    def __init__(self, ref: SubjectRef, concepts: ConceptRepository, source_ids: list[str] | None = None) -> None:
        self._ref = ref
        self._concepts = concepts
        self._source_ids = source_ids or []

    @property
    def curriculum_id(self) -> str:
        """The subject code."""
        return self._ref.subject_code

    def scope_topics(self) -> list[Topic]:
        """Return the combined scope from stored concepts."""
        return _topics_from_concepts(self._concepts.list(self._ref))

    def marking_pattern(self) -> MarkingPattern:
        """University 2/5/10-mark pattern (editable per subject in a later stage)."""
        return DEFAULT_COLLEGE_PATTERN

    def knowledge_source_ids(self) -> list[str]:
        """Return attached knowledge source ids."""
        return list(self._source_ids)


class ExamCurriculum(Curriculum):
    """An exam and stage defined by a config file (e.g. GATE CSE)."""

    def __init__(self, ref: SubjectRef, config: ExamConfig, concepts: ConceptRepository) -> None:
        self._ref = ref
        self._config = config
        self._concepts = concepts

    @property
    def curriculum_id(self) -> str:
        """'<exam>:<stage>' from the config."""
        return f"{self._config.exam}:{self._config.stage}"

    def scope_topics(self) -> list[Topic]:
        """Return the combined scope from stored concepts."""
        return _topics_from_concepts(self._concepts.list(self._ref))

    def marking_pattern(self) -> MarkingPattern:
        """Marking pattern from the exam config."""
        return self._config.pattern

    def knowledge_source_ids(self) -> list[str]:
        """Exam curricula attach open sources in Stage 8."""
        return []
