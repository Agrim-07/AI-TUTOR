from pathlib import Path

import pytest

from tutor.config.settings import ModelProvider, Settings
from tutor.domain.models import GradeResult, IdeaJudgement, Verdict
from tutor.llm.router import Job, ModelRouter, RouterConfigError

ROUTER_FILE = Path(__file__).resolve().parents[1] / "config" / "model_router.yaml"


@pytest.mark.parametrize("tier", ["small", "default", "quality"])
def test_every_job_resolves_for_each_ollama_tier(tier):
    router = ModelRouter.from_yaml(ROUTER_FILE, "ollama", tier)
    assert all(router.model_for(job) for job in Job)


def test_writer_and_verifier_differ_in_default_tier():
    router = ModelRouter.from_yaml(ROUTER_FILE, "ollama", "default")
    assert router.model_for(Job.TEACHING) != router.model_for(Job.VERIFICATION)
    assert router.model_for(Job.TEACHING) != router.model_for(Job.ASSESSMENT)


def test_bedrock_requires_model_ids_from_env():
    with pytest.raises(RouterConfigError):
        ModelRouter.from_yaml(ROUTER_FILE, "bedrock", "default", env={})


def test_bedrock_ids_are_substituted_not_hardcoded():
    env = {
        "BEDROCK_STRONG_MODEL_ID": "apac.example-strong",
        "BEDROCK_FAST_MODEL_ID": "apac.example-fast",
        "BEDROCK_VERIFIER_MODEL_ID": "apac.example-verifier",
        "BEDROCK_SMALL_MODEL_ID": "apac.example-small",
        "BEDROCK_EMBED_MODEL_ID": "example-embed",
    }
    router = ModelRouter.from_yaml(ROUTER_FILE, "bedrock", "default", env=env)
    assert router.model_for(Job.PLANNING) == "apac.example-strong"


def test_unknown_tier_is_rejected():
    with pytest.raises(RouterConfigError):
        ModelRouter.from_yaml(ROUTER_FILE, "ollama", "huge")


def test_settings_default_to_offline_ollama(monkeypatch):
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.model_provider is ModelProvider.OLLAMA
    assert settings.telegram_bot_token is None


def test_grade_result_lists_missing_ideas():
    result = GradeResult(
        verdict=Verdict.PARTLY,
        judgements=(
            IdeaJudgement("stack is LIFO", True, "last one in comes out first"),
            IdeaJudgement("O(1) push", False),
        ),
    )
    assert result.missing_ideas == ["O(1) push"]
