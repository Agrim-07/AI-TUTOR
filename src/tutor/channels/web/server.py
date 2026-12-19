"""Web chat adapter: FastAPI + Server-Sent Events. Thin: validation and transport only."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from tutor.channels.base import InboundMessage, OutboundReply, TutorPort

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class ChatRequest(BaseModel):
    """Body of POST /api/chat."""

    user_id: str
    message: str = Field(default="", max_length=20000)

    @field_validator("user_id")
    @classmethod
    def _valid_user_id(cls, value: str) -> str:
        if not USER_ID_PATTERN.match(value):
            raise ValueError("invalid user id")
        return value


def _sse(event: dict[str, object]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _event_stream(tutor: TutorPort, message: InboundMessage) -> AsyncIterator[str]:
    try:
        async for part in tutor.handle(message):
            if isinstance(part, OutboundReply):
                yield _sse({"type": "reply", "text": part.text, "buttons": part.buttons, "files": part.files})
            else:
                yield _sse({"type": "delta", "text": part})
    except Exception:  # last-resort boundary: never leak internals to the browser
        logger.exception("unhandled error in chat stream")
        yield _sse({"type": "reply", "text": "Something went wrong on our side. Please try again.", "buttons": []})
    yield _sse({"type": "done"})


def create_web_app(
    tutor: TutorPort, max_message_chars: int, on_startup: Callable[[], Awaitable[None]] | None = None
) -> FastAPI:
    """Build the FastAPI app around an already-wired tutor (composition happens in tutor.app)."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(on_startup()) if on_startup else None  # never block startup on warm-up
        yield
        if task and not task.done():
            task.cancel()

    app = FastAPI(title="AI Study Tutor", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> StreamingResponse:
        if len(request.message) > max_message_chars:
            raise HTTPException(status_code=413, detail=f"Message too long (max {max_message_chars} characters).")
        inbound = InboundMessage(user_id=request.user_id, text=request.message)
        return StreamingResponse(
            _event_stream(tutor, inbound),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
