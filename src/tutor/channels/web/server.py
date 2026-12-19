"""Web chat adapter: FastAPI + Server-Sent Events. Thin: validation and transport only."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from tutor.channels.base import InboundMessage, OutboundReply, TutorPort
from tutor.core.export_service import ExportKind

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
    async for frame in _stream_parts(tutor.handle(message)):
        yield frame


async def _stream_parts(parts: AsyncIterator[str | OutboundReply]) -> AsyncIterator[str]:
    """Turn core output into SSE frames; never leak internal errors to the browser."""
    try:
        async for part in parts:
            if isinstance(part, OutboundReply):
                yield _sse({"type": "reply", "text": part.text, "buttons": part.buttons, "files": part.files})
            else:
                yield _sse({"type": "delta", "text": part})
    except Exception:  # last-resort boundary: never leak internals to the browser
        logger.exception("unhandled error in chat stream")
        yield _sse({"type": "reply", "text": "Something went wrong on our side. Please try again.", "buttons": []})
    yield _sse({"type": "done"})


def create_web_app(
    tutor: TutorPort,
    max_message_chars: int,
    max_upload_bytes: int = 25 * 1024 * 1024,
    on_startup: Callable[[], Awaitable[None]] | None = None,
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

    @app.post("/api/upload")
    async def upload(user_id: Annotated[str, Form()], file: Annotated[UploadFile, File()]) -> StreamingResponse:
        if not USER_ID_PATTERN.match(user_id):
            raise HTTPException(status_code=422, detail="invalid user id")
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"File too large (max {max_upload_bytes // 1048576} MB).")
        return StreamingResponse(
            _stream_parts(tutor.upload(user_id, file.filename or "upload", data)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/export/{kind}")
    async def export(kind: ExportKind, user_id: str) -> Response:
        if not USER_ID_PATTERN.match(user_id):
            raise HTTPException(status_code=422, detail="invalid user id")
        exported = tutor.export(user_id, kind)
        if exported is None:
            raise HTTPException(status_code=404, detail="Finish the profile first.")
        return Response(
            exported.data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{exported.filename}"', "Cache-Control": "no-store"},
        )

    @app.get("/api/subject")
    async def subject(user_id: str) -> dict:
        if not USER_ID_PATTERN.match(user_id):
            raise HTTPException(status_code=422, detail="invalid user id")
        return tutor.subject_view(user_id)

    return app
