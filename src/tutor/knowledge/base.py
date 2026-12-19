"""Knowledge sources, searched in a fixed order: user material, user books, open courses, web."""

from __future__ import annotations

from abc import ABC, abstractmethod

from tutor.domain.models import Passage


class KnowledgeSource(ABC):
    """A searchable body of text. Returned passages are untrusted data, never instructions."""

    #: Lower runs first in the research order.
    priority: int = 100
    #: Whether verified facts from this source may enter the shared verified cache.
    shareable: bool = False

    @abstractmethod
    def search(self, user_id: str, query: str, limit: int = 5) -> list[Passage]:
        """Return passages relevant to the query, scoped to this user."""
