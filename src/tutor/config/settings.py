"""Typed settings loaded from environment / .env. Secrets are SecretStr and never logged."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelProvider(StrEnum):
    """Which LLMProvider implementation to build."""

    OLLAMA = "ollama"
    BEDROCK = "bedrock"
    OPENAI_COMPATIBLE = "openai_compatible"  # hosted: data leaves the machine (docs/PRIVACY.md)


class ModelTier(StrEnum):
    """Model size tier for local models."""

    SMALL = "small"
    DEFAULT = "default"
    QUALITY = "quality"


class RepositoryBackend(StrEnum):
    """Which repository implementation to build."""

    SQLITE = "sqlite"
    DYNAMODB = "dynamodb"


class Settings(BaseSettings):
    """All runtime configuration. Defaults run fully offline with Ollama + SQLite."""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    model_provider: ModelProvider = ModelProvider.OLLAMA
    model_tier: ModelTier = ModelTier.DEFAULT
    model_router_file: Path = PROJECT_ROOT / "config" / "model_router.yaml"
    llm_context_tokens: int = Field(default=6144, ge=2048, le=32768)
    ollama_timeout_seconds: float = Field(default=300.0, ge=30)  # raise it for a 7B model on CPU
    verify_claims: bool = True  # cross-check extracted claims with the verifier model (background)
    llm_max_output_tokens: int = Field(default=2048, ge=256, le=16384)  # caps runaway generations

    ollama_host: str = "http://localhost:11434"
    # Keep one Ollama chat model loaded at a time and switch explicitly (4 GB GPUs; works around an
    # Ollama scheduler wedge). Set false on a GPU that holds the writer and assessor models together.
    ollama_one_chat_model: bool = True
    use_strands: bool = True  # run the jobs in model_router.yaml 'strands_jobs' as Strands Agents
    ollama_keep_alive: str = "30m"  # keep models loaded between turns (reloads cost ~30-60 s on a 4 GB GPU)

    # Bedrock: region and model ids are separate settings; ids may need a profile prefix.
    bedrock_region: str = "us-east-1"
    bedrock_strong_model_id: str = ""
    bedrock_fast_model_id: str = ""
    bedrock_verifier_model_id: str = ""
    bedrock_small_model_id: str = ""
    bedrock_embed_model_id: str = ""
    bedrock_guardrail_id: str = ""
    bedrock_guardrail_version: str = "DRAFT"
    bedrock_max_tokens: int = Field(default=2048, ge=256, le=32000)

    # OpenAI-compatible hosted models (OpenAI, Groq, OpenRouter, Together, vLLM, LM Studio, ...).
    # The key comes ONLY from .env; it is a SecretStr so it never appears in logs or reprs.
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    openai_strong_model_id: str = ""
    openai_fast_model_id: str = ""
    openai_verifier_model_id: str = ""
    openai_small_model_id: str = ""
    openai_embed_model_id: str = ""
    hosted_timeout_seconds: float = Field(default=120.0, ge=5)
    hosted_max_tokens: int = Field(default=2048, ge=128)

    repository_backend: RepositoryBackend = RepositoryBackend.SQLITE
    sqlite_path: Path = PROJECT_ROOT / "data" / "tutor.db"
    dynamodb_region: str = "us-east-1"
    dynamodb_endpoint_url: str | None = None  # e.g. http://localhost:4566 for LocalStack
    dynamodb_table_prefix: str = "ai_tutor_"

    data_dir: Path = PROJECT_ROOT / "data"
    exams_dir: Path = PROJECT_ROOT / "config" / "exams"
    mark_bands_file: Path = PROJECT_ROOT / "config" / "mark_bands.yaml"
    guardrails_file: Path = PROJECT_ROOT / "config" / "guardrails.yaml"
    guardrails_enabled: bool = True  # Stage 9 rule checks on every chat turn (crisis, prompt extraction, size)
    ocr_enabled: bool = True  # local RapidOCR for scanned papers and photos
    samples_dir: Path = PROJECT_ROOT / "samples" / "syllabus"
    web_host: str = "127.0.0.1"
    web_port: int = Field(default=8000, ge=1, le=65535)
    telegram_bot_token: SecretStr | None = None  # set it to run the Telegram bot inside the web process
    # Comma-separated Telegram user ids allowed to use the bot (empty = anyone who finds it). A bot is
    # public by default and runs on THIS machine's models, so set this for a demo.
    telegram_allowed_user_ids: str = ""

    max_message_chars: int = Field(default=4000, ge=100)
    max_upload_mb: int = Field(default=25, ge=1)
    rate_limit_per_minute: int = Field(default=30, ge=1)
    verified_cache_ttl_days: int = Field(default=30, ge=1)
    log_level: str = "INFO"

    @field_validator("telegram_bot_token", "openai_api_key", "dynamodb_endpoint_url", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        """Treat empty .env entries as 'not configured'."""
        return None if isinstance(value, str) and not value.strip() else value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (composition root reads it once)."""
    return Settings()
