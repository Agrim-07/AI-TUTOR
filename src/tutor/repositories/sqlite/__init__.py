"""SQLite implementations of every repository interface (default backend)."""

from tutor.repositories.sqlite.database import SQLiteDatabase
from tutor.repositories.sqlite.subject_repos import (
    SQLiteArtifactRepository,
    SQLiteAttemptRepository,
    SQLiteClaimRepository,
    SQLiteConceptRepository,
    SQLiteDocumentRepository,
    SQLiteLessonRepository,
    SQLiteMasteryRepository,
    SQLiteMisconceptionRepository,
    SQLitePYQRepository,
    SQLiteReviewRepository,
    SQLiteSubjectStateRepository,
)
from tutor.repositories.sqlite.user_repos import (
    SQLiteCacheRepository,
    SQLiteProfileRepository,
    SQLiteSessionStateRepository,
    SQLiteSubjectRepository,
    SQLiteTraceRepository,
    SQLiteUserSettingsRepository,
)

__all__ = [
    "SQLiteArtifactRepository",
    "SQLiteAttemptRepository",
    "SQLiteCacheRepository",
    "SQLiteClaimRepository",
    "SQLiteConceptRepository",
    "SQLiteDatabase",
    "SQLiteDocumentRepository",
    "SQLiteLessonRepository",
    "SQLiteMasteryRepository",
    "SQLiteMisconceptionRepository",
    "SQLitePYQRepository",
    "SQLiteProfileRepository",
    "SQLiteReviewRepository",
    "SQLiteSessionStateRepository",
    "SQLiteSubjectRepository",
    "SQLiteSubjectStateRepository",
    "SQLiteTraceRepository",
    "SQLiteUserSettingsRepository",
]
