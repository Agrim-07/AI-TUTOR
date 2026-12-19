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

    @classmethod
    def from_yaml(cls, path: Path, provider: str, tier: str, env: Mapping[str, str] | None = None) -> ModelRouter:
        """Load and validate the router file; ``${VAR}`` placeholders are filled from ``env``."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        models = {
            prov: {
                t: {role: Template(mid).safe_substitute(env or {}) for role, mid in roles.items()}
                for t, roles in tiers.items()
            }
            for prov, tiers in data["models"].items()
        }
        router = cls(jobs=data["jobs"], models=models, provider=provider, tier=tier)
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

    def model_for(self, job: Job) -> str:
        """Return the concrete model id to use for a job."""
        return self._table()[self.jobs[job.value]]

    def _table(self) -> dict[str, str]:
        try:
            return self.models[self.provider][self.tier]
        except KeyError as exc:
            raise RouterConfigError(f"no models for provider={self.provider} tier={self.tier}") from exc
