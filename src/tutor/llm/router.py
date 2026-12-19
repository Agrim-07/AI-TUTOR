"""Model router: job -> tier -> model id, all from config (swap a model = edit YAML)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from string import Template

import yaml


class Job(StrEnum):
    """Every kind of model call the system makes."""

    DEEP_ANALYSIS = "deep_analysis"
    PLANNING = "planning"
    SOLUTIONS = "solutions"
    VERIFICATION = "verification"
    TEACHING = "teaching"
    ROUTING = "routing"
    ASSESSMENT = "assessment"
    GUARDRAIL = "guardrail"
    TOPIC_MATCHING = "topic_matching"
    PYQ_MAPPING = "pyq_mapping"
    EMBEDDING = "embedding"


BACKEND_PREFIXES = ("ollama:", "openai:", "bedrock:", "strands:")
STRANDS_PROVIDER = "ollama"  # Strands runs on its OllamaModel here; BedrockModel is the Stage 11 path


class RouterConfigError(ValueError):
    """Raised when the router config is incomplete or inconsistent."""


@dataclass(frozen=True)
class ModelRouter:
    """Resolves the model id for a job under a given provider and tier.

    OCP: new jobs, tiers or providers are YAML additions, not code changes.
    """

    jobs: dict[str, str]
    models: dict[str, dict[str, dict[str, str]]]
    provider: str
    tier: str
    strands_jobs: frozenset[str] = frozenset()  # these jobs run as Strands Agents (Ollama provider only)

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        provider: str,
        tier: str,
        env: Mapping[str, str] | None = None,
        *,
        use_strands: bool = True,
    ) -> ModelRouter:
        """Load and validate the router file; ``${VAR}`` placeholders are filled from ``env``."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        models = {
            prov: {
                t: {role: Template(mid).safe_substitute(env or {}) for role, mid in roles.items()}
                for t, roles in tiers.items()
            }
            for prov, tiers in data["models"].items()
        }
        strands = frozenset(data.get("strands_jobs") or []) if use_strands else frozenset()
        router = cls(jobs=data["jobs"], models=models, provider=provider, tier=tier, strands_jobs=strands)
        router.validate()
        return router

    def validate(self) -> None:
        """Fail fast if any job maps to a role that has no model."""
        table = self._table()
        for job in Job:
            role = self.jobs.get(job.value)
            if role is None:
                raise RouterConfigError(f"job '{job.value}' has no role mapping")
            if role not in table:
                raise RouterConfigError(f"role '{role}' missing for {self.provider}/{self.tier}")
            if "${" in table[role] or not table[role].strip():
                raise RouterConfigError(f"role '{role}' uses an unset env var or empty model id: {table[role]!r}")
        unknown = self.strands_jobs - {job.value for job in Job}
        if unknown:
            raise RouterConfigError(f"strands_jobs names unknown jobs: {sorted(unknown)}")

    def model_for(self, job: Job) -> str:
        """Return the concrete model id to use for a job (``strands:<id>`` when it runs as a Strands Agent)."""
        model_id = self._table()[self.jobs[job.value]]
        explicit = model_id.startswith(BACKEND_PREFIXES)  # e.g. 'openai:gpt-x' keeps its own backend
        if job.value in self.strands_jobs and self.provider == STRANDS_PROVIDER and not explicit:
            return f"strands:{model_id}"
        return model_id

    def _table(self) -> dict[str, str]:
        try:
            return self.models[self.provider][self.tier]
        except KeyError as exc:
            raise RouterConfigError(f"no models for provider={self.provider} tier={self.tier}") from exc
