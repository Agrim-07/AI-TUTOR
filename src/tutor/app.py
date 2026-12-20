"""Composition root: the only place that knows concrete classes (DIP / dependency injection)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections.abc import Callable
from dataclasses import dataclass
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
from tutor.core.pyq_export import PYQDocuments
from tutor.core.pyq_handler import PYQHandler
from tutor.core.pyq_service import PYQService
from tutor.core.subject_setup import SubjectSetup
from tutor.core.syllabus_service import SyllabusService
from tutor.core.teaching_handler import TeachingHandler
from tutor.core.tutor_service import TutorService
from tutor.curriculum.exam_config import ExamCatalog
from tutor.domain.models import utc_now
from tutor.guardrails.rules import RuleGuardrail
from tutor.ingestion.topic_extractor import LLMTopicExtractor
from tutor.llm.base import LLMProvider
from tutor.llm.ollama_gate import ModelSwapGate
from tutor.llm.ollama_provider import OllamaProvider, ollama_unloader
from tutor.llm.openai_provider import OpenAICompatibleProvider
from tutor.llm.router import Job, ModelRouter
from tutor.llm.routing_provider import RoutingProvider, hosted_jobs
from tutor.llm.strands_bedrock_provider import StrandsBedrockProvider, bedrock_available
from tutor.llm.strands_provider import StrandsOllamaProvider, strands_available
from tutor.logging_setup import configure_logging
from tutor.profile.flow import ProfileFlow
from tutor.pyq.mapper import PYQMapper
from tutor.pyq.ocr import OcrEngine, RapidOcrEngine
from tutor.pyq.solutions import MarkBands, SolutionWriter
from tutor.rendering.pdf import ReportLabRenderer
from tutor.repositories import sqlite as repo
from tutor.storage.base import LocalBlobStorage
from tutor.teaching.claims import ClaimExtractor
from tutor.teaching.verifier import ClaimVerifier
from tutor.teaching.writer import Writer

logger = logging.getLogger(__name__)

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
    ollama = httpx.AsyncClient(base_url=settings.ollama_host, timeout=settings.ollama_timeout_seconds)
    # One gate for every path into this Ollama server (direct and Strands); see llm/ollama_gate.py.
    gate = ModelSwapGate(ollama_unloader(ollama)) if settings.ollama_one_chat_model else None
    direct = OllamaProvider(
        ollama,
        settings.llm_context_tokens,
        settings.ollama_keep_alive,
        gate=gate,
        max_output_tokens=settings.llm_max_output_tokens,
    )
    backends: dict[str, LLMProvider] = {"ollama": direct}
    if settings.use_strands and strands_available():
        backends["strands"] = StrandsOllamaProvider(
            settings.ollama_host,
            settings.llm_context_tokens,
            settings.ollama_keep_alive,
            embedder=direct,
            gate=gate,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    if settings.model_provider is ModelProvider.BEDROCK and bedrock_available():
        # Only here, only when chosen: no AWS session exists until the first call (strands_bedrock_provider).
        backends["bedrock"] = StrandsBedrockProvider(
            settings.bedrock_region,
            max_tokens=settings.bedrock_max_tokens,
            guardrail_id=settings.bedrock_guardrail_id,
            guardrail_version=settings.bedrock_guardrail_version,
        )
    if settings.openai_api_key is not None:
        hosted = httpx.AsyncClient(base_url=settings.openai_base_url, timeout=settings.hosted_timeout_seconds)
        backends["openai"] = OpenAICompatibleProvider(
            hosted, settings.openai_api_key, max_tokens=settings.hosted_max_tokens
        )
    default = DEFAULT_BACKEND[settings.model_provider]
    if default not in backends:
        raise RuntimeError(
            f"MODEL_PROVIDER={settings.model_provider.value} is not available: "
            + ("set OPENAI_API_KEY in .env" if default == "openai" else "install strands-agents (it brings boto3)")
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
    use_strands = settings.use_strands and strands_available()
    if settings.use_strands and not use_strands:
        logger.warning("strands-agents is not installed; Strands jobs call Ollama directly")
    return ModelRouter.from_yaml(
        settings.model_router_file,
        settings.model_provider.value,
        settings.model_tier.value,
        env=env,
        use_strands=use_strands,
    )


def build_tutor(
    settings: Settings,
    llm: LLMProvider | None = None,
    jobs: JobRunner | None = None,
    clock: Callable[[], datetime] = utc_now,
    ocr: OcrEngine | None = None,
) -> TutorService:
    """Wire the tutor core from settings; llm, jobs, clock and OCR can be injected (tests)."""
    if ocr is None and settings.ocr_enabled:
        ocr = RapidOcrEngine()  # loads its models lazily, on the first scan
    return _wire(settings, llm or build_llm(settings), build_router(settings), jobs or AsyncioJobRunner(), clock, ocr)


def _wire(
    settings: Settings,
    llm: LLMProvider,
    router: ModelRouter,
    jobs: JobRunner,
    clock: Callable[[], datetime],
    ocr: OcrEngine | None,
) -> TutorService:
    db = repo.SQLiteDatabase(settings.sqlite_path)
    concepts, mastery = repo.SQLiteConceptRepository(db), repo.SQLiteMasteryRepository(db)
    artifacts, user_settings = repo.SQLiteArtifactRepository(db), repo.SQLiteUserSettingsRepository(db)
    documents, storage = repo.SQLiteDocumentRepository(db), LocalBlobStorage(settings.data_dir / "uploads")
    lessons, attempts = repo.SQLiteLessonRepository(db), repo.SQLiteAttemptRepository(db)
    claim_repo, pyq_repo = repo.SQLiteClaimRepository(db), repo.SQLitePYQRepository(db)
    verifier = ClaimVerifier(llm, router, claim_repo) if settings.verify_claims else None
    claims = ClaimExtractor(llm, router, claim_repo, verifier)
    semantic = SemanticMatcher(llm, router, repo.SQLiteCacheRepository(db))
    bands = MarkBands.from_yaml(settings.mark_bands_file)
    pyqs = PYQService(
        pyqs=pyq_repo,
        concepts=concepts,
        documents=documents,
        artifacts=artifacts,
        lessons=lessons,
        storage=storage,
        mapper=PYQMapper(llm, router, semantic),
        solutions=SolutionWriter(llm, router, bands),
        claims=claims,
        jobs=jobs,
        ocr=ocr,
        max_bytes=settings.max_upload_mb * MB,
    )
    plans = PlanService(concepts, mastery, artifacts, pyq_frequency=pyqs.frequency)
    syllabus = SyllabusService(
        concepts=concepts,
        documents=documents,
        artifacts=artifacts,
        storage=storage,
        extractor=LLMTopicExtractor(llm, router),
        analyzer=DeepAnalyzer(llm, router, concepts, artifacts),
        jobs=jobs,
        max_upload_bytes=settings.max_upload_mb * MB,
    )
    exports = ExportService(
        concepts,
        lessons,
        attempts,
        claim_repo,
        mastery,
        ReportLabRenderer(),
        PYQDocuments(pyq_repo, concepts, bands.label),
    )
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
        claims=claims,
        jobs=jobs,
        semantic=semantic,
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
        pyqs=PYQHandler(pyqs),
        pyq_service=pyqs,
        clock=clock,
        guardrail=RuleGuardrail.from_yaml(settings.guardrails_file) if settings.guardrails_enabled else None,
    )


@dataclass(frozen=True)
class Runtime:
    """Everything a channel process needs: the wired tutor and the models to warm up."""

    settings: Settings
    tutor: TutorService
    llm: LLMProvider
    warm_models: list[str]
    hosted_jobs: dict[str, str]

    async def warm_up(self) -> None:
        """Preload the teaching and assessment models (never blocks startup)."""
        await self.llm.warm_up(self.warm_models)


def build_runtime(settings: Settings) -> Runtime:
    """The composition root shared by the web app and the Telegram bot (separate processes)."""
    llm, router = build_llm(settings), build_router(settings)
    hosted = hosted_job_report(settings, router)
    if hosted:
        logger.warning("DATA LEAVES THIS MACHINE: these jobs use hosted models: %s", hosted)
    ocr = RapidOcrEngine() if settings.ocr_enabled else None  # models load on the first scan
    tutor = _wire(settings, llm, router, AsyncioJobRunner(), utc_now, ocr)
    warm = [router.model_for(Job.TEACHING), router.model_for(Job.ASSESSMENT)]
    return Runtime(settings, tutor, llm, warm, hosted)


def create_app() -> FastAPI:
    """ASGI factory used by uvicorn; warms up the chat models in the background at startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    runtime = build_runtime(settings)
    return create_web_app(
        runtime.tutor,
        settings.max_message_chars,
        settings.max_upload_mb * MB,
        on_startup=runtime.warm_up,
        hosted_jobs=runtime.hosted_jobs,
    )


def main() -> None:
    """Run the web app."""
    settings = get_settings()
    uvicorn.run("tutor.app:create_app", factory=True, host=settings.web_host, port=settings.web_port)


async def run_telegram(stop: asyncio.Event | None = None) -> None:
    """Run the Telegram bot until ``stop`` is set (or the process is interrupted)."""
    from telegram.error import InvalidToken

    from tutor.channels.telegram.bot import TelegramAdapter
    from tutor.channels.telegram.bridge import TelegramBridge, parse_allowlist

    settings = get_settings()
    configure_logging(settings.log_level, settings.data_dir / "logs" / "telegram.log")
    if settings.telegram_bot_token is None:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set in .env; the Telegram bot is optional.")
    allowed = parse_allowlist(settings.telegram_allowed_user_ids)
    if not allowed:
        logger.warning("TELEGRAM_ALLOWED_USER_IDS is empty: anyone who finds the bot can use this machine's models")
    runtime = build_runtime(settings)
    bridge = TelegramBridge(runtime.tutor, settings.max_upload_mb * MB, allowed)
    adapter = TelegramAdapter(runtime.tutor, settings.telegram_bot_token.get_secret_value(), bridge)
    stop = stop or asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):  # systemd stops services with SIGTERM
        with contextlib.suppress(NotImplementedError, AttributeError):  # Windows: Ctrl+C still works
            loop.add_signal_handler(sig, stop.set)
    starting, stopping = asyncio.create_task(adapter.start()), asyncio.create_task(stop.wait())
    warm: asyncio.Task[None] | None = None
    try:
        await asyncio.wait({starting, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if starting.done():
            starting.result()  # raises if startup failed
            warm = asyncio.create_task(runtime.warm_up())
            await stopping
    except InvalidToken:  # its message contains the token: never show or chain it
        logger.error("Telegram rejected TELEGRAM_BOT_TOKEN")
        raise SystemExit("Telegram rejected TELEGRAM_BOT_TOKEN; copy it again from @BotFather into .env.") from None
    finally:
        for task in (starting, stopping, warm):
            if task is not None:
                task.cancel()
        await adapter.stop()


if __name__ == "__main__":
    main()
