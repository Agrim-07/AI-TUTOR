"""Composition root: the only place that knows concrete classes (DIP / dependency injection)."""

from __future__ import annotations

import logging

import httpx
import uvicorn
from fastapi import FastAPI

from tutor.assessment.assessor import Assessor
from tutor.channels.web.server import create_web_app
from tutor.config.settings import Settings, get_settings
from tutor.core.tutor_service import TutorService
from tutor.llm.base import LLMProvider
from tutor.llm.ollama_provider import OllamaProvider
from tutor.llm.router import Job, ModelRouter
from tutor.logging_setup import configure_logging
from tutor.profile.flow import ProfileFlow
from tutor.repositories.sqlite import (
    SQLiteDatabase,
    SQLiteMasteryRepository,
    SQLiteProfileRepository,
    SQLiteSessionStateRepository,
    SQLiteTraceRepository,
)
from tutor.teaching.writer import Writer

logger = logging.getLogger(__name__)

LLM_TIMEOUT_SECONDS = 300.0


def build_llm(settings: Settings) -> LLMProvider:
    """Create the configured LLM provider (Bedrock is added in Stage 11)."""
    client = httpx.AsyncClient(base_url=settings.ollama_host, timeout=LLM_TIMEOUT_SECONDS)
    return OllamaProvider(client, settings.llm_context_tokens, settings.ollama_keep_alive)


def build_router(settings: Settings) -> ModelRouter:
    """Load the model router for the configured provider and tier."""
    env = {
        "BEDROCK_STRONG_MODEL_ID": settings.bedrock_strong_model_id,
        "BEDROCK_FAST_MODEL_ID": settings.bedrock_fast_model_id,
        "BEDROCK_VERIFIER_MODEL_ID": settings.bedrock_verifier_model_id,
        "BEDROCK_SMALL_MODEL_ID": settings.bedrock_small_model_id,
        "BEDROCK_EMBED_MODEL_ID": settings.bedrock_embed_model_id,
    }
    return ModelRouter.from_yaml(
        settings.model_router_file, settings.model_provider.value, settings.model_tier.value, env=env
    )


def build_tutor(settings: Settings, llm: LLMProvider | None = None) -> TutorService:
    """Wire the tutor core from settings; ``llm`` can be injected (tests)."""
    llm = llm or build_llm(settings)
    return _wire(settings, llm, build_router(settings))


def _wire(settings: Settings, llm: LLMProvider, router: ModelRouter) -> TutorService:
    db = SQLiteDatabase(settings.sqlite_path)
    return TutorService(
        profiles=SQLiteProfileRepository(db),
        sessions=SQLiteSessionStateRepository(db),
        mastery=SQLiteMasteryRepository(db),
        traces=SQLiteTraceRepository(db),
        profile_flow=ProfileFlow(),
        writer=Writer(llm, router),
        assessor=Assessor(llm, router),
    )


def create_app() -> FastAPI:
    """ASGI factory used by uvicorn; warms up the chat models in the background at startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    llm, router = build_llm(settings), build_router(settings)
    warm = [router.model_for(Job.TEACHING), router.model_for(Job.ASSESSMENT)]
    return create_web_app(
        _wire(settings, llm, router), settings.max_message_chars, on_startup=lambda: llm.warm_up(warm)
    )


def main() -> None:
    """Run the web app."""
    settings = get_settings()
    uvicorn.run("tutor.app:create_app", factory=True, host=settings.web_host, port=settings.web_port)


if __name__ == "__main__":
    main()
