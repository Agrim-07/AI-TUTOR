"""Curriculum abstraction. Teaching, PYQ mapping, planning and PDFs depend only on this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from tutor.domain.models import Topic


@dataclass(frozen=True)
class MarkingPattern:
    """Exam/marking information used by the planner and solutions writer."""

    description: str
    mark_bands: tuple[int, ...] = (2, 5, 10)
    negative_marking: bool = False


class Curriculum(ABC):
    """A study scope: a college subject (by code) or an exam stage.

    LSP: CollegeSubjectCurriculum and ExamCurriculum are used interchangeably.
    """

    @property
    @abstractmethod
    def curriculum_id(self) -> str:
        """Stable id: the subject CODE (e.g. 'TCS 514') or '<exam>:<stage>'."""

    @abstractmethod
    def scope_topics(self) -> list[Topic]:
        """Return the combined scope: official topics plus taught-in-class additions."""

    @abstractmethod
    def marking_pattern(self) -> MarkingPattern:
        """Marks/pattern info."""

    @abstractmethod
    def knowledge_source_ids(self) -> list[str]:
        """Ids of knowledge sources attached to this curriculum."""
