"""Web chat adapter: FastAPI + Server-Sent Events. Thin: validation and transport only."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tutor.channels.base import InboundMessage, OutboundReply, TutorPort
from tutor.channels.web.identity import DeviceIdResolver, IdentityResolver
from tutor.core.export_service import ExportKind

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    """Body of POST /api/chat (the user id comes from the IdentityResolver, never from the body)."""

    message: str = Field(default="", max_length=20000)
    # The check question on screen when the user sent this ("" = none yet; missing = an old client).
    reply_to: str | None = Field(default=None, max_length=64)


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
                yield _sse(
                    {
                        "type": "reply",
                        "text": part.text,
                        "buttons": part.buttons,
                        "files": part.files,
                        "question_id": part.question_id,
                    }
                )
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
    hosted_jobs: dict[str, str] | None = None,
    identity: IdentityResolver | None = None,
) -> FastAPI:
    """Build the FastAPI app around an already-wired tutor (composition happens in tutor.app)."""
    resolver = identity or DeviceIdResolver()

    async def resolve_user(request: Request) -> str:
        return await resolver(request)

    current_user = Depends(resolve_user)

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
    async def health() -> dict[str, object]:
        # hosted_jobs drives the "data leaves this machine" banner in the UI.
        return {"status": "ok", "hosted_jobs": hosted_jobs or {}}

    @app.post("/api/chat")
    async def chat(request: ChatRequest, user_id: str = current_user) -> StreamingResponse:
        if len(request.message) > max_message_chars:
            raise HTTPException(status_code=413, detail=f"Message too long (max {max_message_chars} characters).")
        inbound = InboundMessage(user_id=user_id, text=request.message, reply_to=request.reply_to)
        return StreamingResponse(
            _event_stream(tutor, inbound),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/upload")
    async def upload(file: Annotated[UploadFile, File()], user_id: str = current_user) -> StreamingResponse:
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"File too large (max {max_upload_bytes // 1048576} MB).")
        return StreamingResponse(
            _stream_parts(tutor.upload(user_id, file.filename or "upload", data)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/export/{kind}")
    async def export(kind: ExportKind, user_id: str = current_user) -> Response:
        exported = tutor.export(user_id, kind)
        if exported is None:
            raise HTTPException(status_code=404, detail="Finish the profile first.")
        return Response(
            exported.data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{exported.filename}"', "Cache-Control": "no-store"},
        )

    @app.get("/api/subject")
    async def subject(user_id: str = current_user) -> dict:
        return tutor.subject_view(user_id)

    return app
