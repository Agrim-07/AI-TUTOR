"""Blob storage for user uploads: local disk now, S3 behind the same interface (Stage 11).

Uploads are stored per user only, never shared, never used for training, and deletable.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str) -> str:
    """Strip any path and unsafe characters from a user-supplied filename."""
    base = Path(name.replace("\\", "/")).name
    cleaned = _UNSAFE.sub("_", base).strip("._") or "upload"
    return cleaned[-100:]


def user_prefix(user_id: str) -> str:
    """Opaque per-user folder name (no raw ids in paths)."""
    return hashlib.sha256(user_id.encode()).hexdigest()[:24]


class BlobStorage(ABC):
    """Stores bytes under a key that always begins with the user's own prefix."""

    @abstractmethod
    def put(self, user_id: str, key: str, data: bytes) -> str:
        """Store bytes and return the full storage key."""

    @abstractmethod
    def get(self, user_id: str, key: str) -> bytes:
        """Read bytes; a key outside the user's prefix is rejected."""

    @abstractmethod
    def delete_user(self, user_id: str) -> None:
        """Delete everything stored for the user."""


class StorageAccessError(PermissionError):
    """Raised when a key does not belong to the requesting user."""


class LocalBlobStorage(BlobStorage):
    """Files under <root>/<user prefix>/<key>."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    def put(self, user_id: str, key: str, data: bytes) -> str:
        """Write the file (parents created) and return the user-prefixed key."""
        full_key = f"{user_prefix(user_id)}/{key}"
        path = self._resolve(user_id, full_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return full_key

    def get(self, user_id: str, key: str) -> bytes:
        """Read the file if it belongs to the user."""
        return self._resolve(user_id, key).read_bytes()

    def delete_user(self, user_id: str) -> None:
        """Remove the user's folder."""
        folder = self._root / user_prefix(user_id)
        if folder.exists():
            for path in sorted(folder.rglob("*"), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
            folder.rmdir()

    def _resolve(self, user_id: str, key: str) -> Path:
        path = (self._root / key).resolve()
        if not key.startswith(f"{user_prefix(user_id)}/") or self._root not in path.parents:
            raise StorageAccessError("storage key does not belong to this user")
        return path
