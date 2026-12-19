"""Teaching moves: the Writer picks a few per chunk from profile and mastery signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class MoveContext:
    """Signals used to decide whether a move fits this chunk."""

    topic_title: str
    chunk_title: str
    mastery: float
    is_importance_topic: bool = False
    exam_mode: bool = False


class TeachingMove(ABC):
    """One pedagogical move (definition, analogy, worked example, ...).

    OCP: a new move is a new subclass registered with the selector.
    """

    key: str

    @abstractmethod
    def applies(self, ctx: MoveContext) -> bool:
        """Whether this move suits the learner right now."""

    @abstractmethod
    def instruction(self, ctx: MoveContext) -> str:
        """Prompt fragment telling the Writer how to perform the move."""
