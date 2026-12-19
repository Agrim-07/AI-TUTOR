"""Composition root: the only place that knows concrete classes (DIP / dependency injection)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime

import httpx
import uvicorn
from fastapi import FastAPI

from tutor.analysis.deep_analysis import DeepAnalyzer
from tutor.assessment.assessor import Assessor
from tutor.channels.web.server import create_web_app
from tutor.config.settings import ModelProvider, Settings, get_settings
from tutor.core.concept_matcher import SemanticMatcher
from tutor.core.export_service import ExportService
from tutor.core.jobs import AsyncioJobRunner, JobRunner
from tutor.core.plan_service import PlanService
from tutor.core.subject_setup import SubjectSetup
from tutor.core.syllabus_service import SyllabusService
from tutor.core.teaching_handler import TeachingHandler
from tutor.core.tutor_service import TutorService
from tutor.curriculum.exam_config import ExamCatalog
from tutor.domain.models import utc_now
from tutor.ingestion.topic_extractor import LLMTopicExtractor
from tutor.llm.base import LLMProvider
from tutor.llm.ollama_provider import OllamaProvider
from tutor.llm.openai_provider import OpenAICompatibleProvider
from tutor.llm.router import Job, ModelRouter
from tutor.llm.routing_provider import RoutingProvider, hosted_jobs
from tutor.logging_setup import configure_logging
from tutor.profile.flow import ProfileFlow
from tutor.rendering.pdf import ReportLabRenderer
from tutor.repositories import sqlite as repo
from tutor.storage.base import LocalBlobStorage
from tutor.teaching.claims import ClaimExtractor
from tutor.teaching.writer import Writer

logger = logging.getLogger(__name__)

LLM_TIMEOUT_SECONDS = 300.0
DEFAULT_BACKEND = {
    ModelProvider.OLLAMA: "ollama",
    ModelProvider.BEDROCK: "bedrock",
    ModelProvider.OPENAI_COMPATIBLE: "openai",
}
MB = 1024 * 1024


def build_llm(settings: Settings) -> RoutingProvider:
    """Create the provider: Ollama always (local), an OpenAI-compatible backend only when a key is set.

    Model ids pick their backend by prefix (see routing_provider); unprefixed ids use MODEL_PROVIDER.
    """
    ollama = httpx.AsyncClient(base_url=settings.ollama_host, timeout=LLM_TIMEOUT_SECONDS)
    backends: dict[str, LLMProvider] = {
        "ollama": OllamaProvider(ollama, settings.llm_context_tokens, settings.ollama_keep_alive)
    }
    if settings.openai_api_key is not None:
        hosted = httpx.AsyncClient(base_url=settings.openai_base_url, timeout=settings.hosted_timeout_seconds)
        backends["openai"] = OpenAICompatibleProvider(
            hosted, settings.openai_api_key, max_tokens=settings.hosted_max_tokens
        )
    default = DEFAULT_BACKEND[settings.model_provider]
    if default not in backends:
        raise RuntimeError(
            f"MODEL_PROVIDER={settings.model_provider.value} is not available: "
            + ("set OPENAI_API_KEY in .env" if default == "openai" else "Bedrock arrives in Stage 11")
        )
    return RoutingProvider(default, backends)


def hosted_job_report(settings: Settings, router: ModelRouter) -> dict[str, str]:
    """{job: 'backend:model'} for every job whose model runs off this machine."""
    return hosted_jobs({job.value: router.model_for(job) for job in Job}, DEFAULT_BACKEND[settings.model_provider])


def build_router(settings: Settings) -> ModelRouter:
    """Load the model router for the configured provider and tier."""
    env = {
        "BEDROCK_STRONG_MODEL_ID": settings.bedrock_strong_model_id,
        "BEDROCK_FAST_MODEL_ID": settings.bedrock_fast_model_id,
        "BEDROCK_VERIFIER_MODEL_ID": settings.bedrock_verifier_model_id,
        "BEDROCK_SMALL_MODEL_ID": settings.bedrock_small_model_id,
        "BEDROCK_EMBED_MODEL_ID": settings.bedrock_embed_model_id,
        "OPENAI_STRONG_MODEL_ID": settings.openai_strong_model_id,
        "OPENAI_FAST_MODEL_ID": settings.openai_fast_model_id,
        "OPENAI_VERIFIER_MODEL_ID": settings.openai_verifier_model_id,
        "OPENAI_SMALL_MODEL_ID": settings.openai_small_model_id,
        "OPENAI_EMBED_MODEL_ID": settings.openai_embed_model_id,
    }
    return ModelRouter.from_yaml(
        settings.model_router_file, settings.model_provider.value, settings.model_tier.value, env=env
    )


def build_tutor(
    settings: Settings,
    llm: LLMProvider | None = None,
    jobs: JobRunner | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> TutorService:
    """Wire the tutor core from settings; llm, jobs and clock can be injected (tests)."""
    return _wire(settings, llm or build_llm(settings), build_router(settings), jobs or AsyncioJobRunner(), clock)


def _wire(
    settings: Settings, llm: LLMProvider, router: ModelRouter, jobs: JobRunner, clock: Callable[[], datetime]
) -> TutorService:
    db = repo.SQLiteDatabase(settings.sqlite_path)
    concepts, mastery = repo.SQLiteConceptRepository(db), repo.SQLiteMasteryRepository(db)
    artifacts, user_settings = repo.SQLiteArtifactRepository(db), repo.SQLiteUserSettingsRepository(db)
    plans = PlanService(concepts, mastery, artifacts)
    syllabus = SyllabusService(
        concepts=concepts,
        documents=repo.SQLiteDocumentRepository(db),
        artifacts=artifacts,
        storage=LocalBlobStorage(settings.data_dir / "uploads"),
        extractor=LLMTopicExtractor(llm, router),
        analyzer=DeepAnalyzer(llm, router, concepts, artifacts),
        jobs=jobs,
        max_upload_bytes=settings.max_upload_mb * MB,
    )
    lessons, attempts = repo.SQLiteLessonRepository(db), repo.SQLiteAttemptRepository(db)
    claim_repo = repo.SQLiteClaimRepository(db)
    exports = ExportService(concepts, lessons, attempts, claim_repo, mastery, ReportLabRenderer())
    teaching = TeachingHandler(
        states=repo.SQLiteSubjectStateRepository(db),
        concepts=concepts,
        mastery=mastery,
        attempts=attempts,
        misconceptions=repo.SQLiteMisconceptionRepository(db),
        traces=repo.SQLiteTraceRepository(db),
        plans=plans,
        writer=Writer(llm, router),
        assessor=Assessor(llm, router),
        lessons=lessons,
        claims=ClaimExtractor(llm, router, claim_repo),
        jobs=jobs,
        semantic=SemanticMatcher(llm, router, repo.SQLiteCacheRepository(db)),
        clock=clock,
    )
    subjects = SubjectSetup(
        repo.SQLiteSubjectRepository(db),
        concepts,
        user_settings,
        ExamCatalog.from_dir(settings.exams_dir),
        settings.samples_dir,
    )
    return TutorService(
        profiles=repo.SQLiteProfileRepository(db),
        sessions=repo.SQLiteSessionStateRepository(db),
        settings=user_settings,
        concepts=concepts,
        mastery=mastery,
        profile_flow=ProfileFlow(),
        subjects=subjects,
        syllabus=syllabus,
        plans=plans,
        teaching=teaching,
        exports=exports,
        clock=clock,
    )


def create_app() -> FastAPI:
    """ASGI factory used by uvicorn; warms up the chat models in the background at startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    llm, router = build_llm(settings), build_router(settings)
    warm = [router.model_for(Job.TEACHING), router.model_for(Job.ASSESSMENT)]
    hosted = hosted_job_report(settings, router)
    if hosted:
        logger.warning("DATA LEAVES THIS MACHINE: these jobs use hosted models: %s", hosted)
    tutor = _wire(settings, llm, router, AsyncioJobRunner(), utc_now)
    return create_web_app(
        tutor,
        settings.max_message_chars,
        settings.max_upload_mb * MB,
        on_startup=lambda: llm.warm_up(warm),
        hosted_jobs=hosted,
    )


def main() -> None:
    """Run the web app."""
    settings = get_settings()
    uvicorn.run("tutor.app:create_app", factory=True, host=settings.web_host, port=settings.web_port)


if __name__ == "__main__":
    main()
