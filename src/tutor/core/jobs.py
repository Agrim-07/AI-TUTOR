"""Background job runners. In-process asyncio now; a queue (e.g. SQS + Lambda) can replace it in Phase 2."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

JobFactory = Callable[[], Awaitable[object]]


class JobRunner(ABC):
    """Runs slow work without blocking the user (DIP: the core never touches asyncio tasks directly)."""

    @abstractmethod
    async def submit(self, name: str, job: JobFactory) -> None:
        """Start a job; failures are logged, never raised to the caller."""


class AsyncioJobRunner(JobRunner):
    """Fire-and-forget asyncio tasks, kept referenced so they are not garbage-collected."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[None]] = set()

    async def submit(self, name: str, job: JobFactory) -> None:
        """Schedule the job on the running loop."""
        task = asyncio.create_task(self._guarded(name, job), name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @staticmethod
    async def _guarded(name: str, job: JobFactory) -> None:
        try:
            await job()
        except Exception:
            logger.exception("background job %s failed", name)


class InlineJobRunner(JobRunner):
    """Runs the job to completion immediately (tests and scripts)."""

    async def submit(self, name: str, job: JobFactory) -> None:
        """Await the job now."""
        await AsyncioJobRunner._guarded(name, job)
