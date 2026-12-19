"""Repository interfaces. SQLite is the default; DynamoDB is a drop-in (Stage 11).

ISP: each store gets its own small interface, so a consumer that only needs
mastery never depends on trace or cache methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from tutor.domain.models import MasteryRecord, UserProfile


class ProfileRepository(ABC):
    """Learner profiles, keyed by user id."""

    @abstractmethod
    def get(self, user_id: str) -> UserProfile | None:
        """Return the profile or None if the user is new."""

    @abstractmethod
    def save(self, profile: UserProfile) -> None:
        """Insert or replace a profile."""

    @abstractmethod
    def delete_user(self, user_id: str) -> None:
        """Remove every record for the user (right to delete)."""


class SessionStateRepository(ABC):
    """Opaque per-user conversation/teaching state for exact resume."""

    @abstractmethod
    def load(self, user_id: str) -> dict[str, Any]:
        """Return saved state, or an empty dict."""

    @abstractmethod
    def store(self, user_id: str, state: dict[str, Any]) -> None:
        """Persist state."""


class MasteryRepository(ABC):
    """Per-subtopic mastery with timestamps."""

    @abstractmethod
    def upsert(self, record: MasteryRecord) -> None:
        """Insert or update a mastery record."""

    @abstractmethod
    def for_user(self, user_id: str) -> list[MasteryRecord]:
        """All mastery records of one user."""


class TraceRepository(ABC):
    """Structured agent-step traces."""

    @abstractmethod
    def append(self, user_id: str, agent: str, step: str, payload: dict[str, Any]) -> None:
        """Record one agent step. Payload must already exclude user-uploaded material."""


class CacheRepository(ABC):
    """Key/value cache with expiry (used by the verified-knowledge cache)."""

    @abstractmethod
    def get(self, namespace: str, key: str) -> dict[str, Any] | None:
        """Return a non-expired value or None."""

    @abstractmethod
    def put(self, namespace: str, key: str, value: dict[str, Any], ttl_seconds: int) -> None:
        """Store a value with a time-to-live."""
