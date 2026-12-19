"""ModelSwapGate: one resident Ollama chat model at a time, switched cleanly.

Why: on a small GPU (the demo laptop has 4 GB VRAM) two 3B chat models do not fit together, so every
teach -> check turn swaps the writer (qwen2.5) for the assessor (llama3.2). Ollama 0.40.24's scheduler
wedges if requests for the OLD model keep arriving while it waits to evict it (background jobs do
exactly that): the new model's request then never returns. Reproduced with plain curl, no tutor code.

So the tutor manages the swap itself. Calls for the resident model run concurrently; a call for a
different model stops new admissions, waits for in-flight calls to finish, explicitly unloads the old
model (keep_alive=0), and only then loads the new one. Both the direct Ollama provider and the Strands
provider share one gate, because they talk to the same Ollama server.

SRP: only admission and switching live here; the providers do HTTP.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)

Unload = Callable[[str], Awaitable[None]]


class ModelSwapGate:
    """Admit calls per model; switching models drains in-flight calls and unloads the previous model."""

    def __init__(self, unload: Unload, drain_timeout: float = 180.0) -> None:
        self._unload = unload
        self._drain_timeout = drain_timeout
        self._cond = asyncio.Condition()
        self._resident: str | None = None
        self._wanted: str | None = None  # the model a pending switch is waiting to load
        self._active = 0

    @property
    def resident(self) -> str | None:
        """The chat model the gate believes is loaded."""
        return self._resident

    @asynccontextmanager
    async def use(self, model_id: str) -> AsyncIterator[None]:
        """Hold a slot on ``model_id`` for the duration of one call (or one whole stream)."""
        await self._enter(model_id)
        try:
            yield
        finally:
            async with self._cond:
                self._active -= 1
                self._cond.notify_all()

    async def _enter(self, model_id: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._drain_timeout
        async with self._cond:
            while True:
                # Same model and no switch pending to another model: run alongside the others.
                if self._resident in (None, model_id) and self._wanted in (None, model_id):
                    self._resident = model_id
                    self._active += 1
                    return
                # Claim the next switch; while it is pending, new calls for the old model wait too
                # (otherwise a stream of background calls would starve the switch).
                if self._wanted is None:
                    self._wanted = model_id
                timed_out = loop.time() >= deadline
                if self._wanted == model_id and (self._active == 0 or timed_out):
                    if timed_out:
                        # Safety valve (e.g. a stream abandoned without being closed): proceed, don't hang.
                        logger.warning(
                            "switch to %s waited %.0fs for %d call(s); proceeding",
                            model_id,
                            self._drain_timeout,
                            self._active,
                        )
                    previous, self._resident, self._wanted = self._resident, model_id, None
                    if previous is not None and previous != model_id:
                        await self._safe_unload(previous)
                    self._active += 1
                    self._cond.notify_all()
                    return
                if self._wanted != model_id:
                    await self._cond.wait()  # another switch is pending: wait for it to finish
                    continue
                with contextlib.suppress(TimeoutError):  # claimant: wake at the deadline at the latest
                    await asyncio.wait_for(self._cond.wait(), max(0.01, deadline - loop.time()))

    async def _safe_unload(self, model_id: str) -> None:
        try:
            await self._unload(model_id)
            logger.info("unloaded %s before switching models", model_id)
        except Exception as exc:  # boundary: a failed unload must not block the next call
            logger.warning("could not unload %s (%s); Ollama will evict it itself", model_id, type(exc).__name__)
