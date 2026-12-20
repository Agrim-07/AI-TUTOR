"""The EC2 deploy kit stays in step with the code (no AWS, no network, nothing installed)."""

import configparser
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tutor.config.settings import ModelTier, Settings

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
SETUP = (DEPLOY / "setup.sh").read_text(encoding="utf-8")


def unit(name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.optionxform = str  # keep systemd's key case
    parser.read(DEPLOY / "systemd" / name, encoding="utf-8")
    return parser


def test_every_env_key_setup_writes_is_a_real_setting():
    keys = set(re.findall(r"^\s*set_env (\w+) ", SETUP, flags=re.M))
    assert {"MODEL_TIER", "OLLAMA_ONE_CHAT_MODEL", "WEB_HOST"} <= keys
    fields = {name.upper() for name in Settings.model_fields}
    assert keys <= fields, keys - fields
    assert re.search(r"^\s*set_env OLLAMA_ONE_CHAT_MODEL false", SETUP, flags=re.M)
    assert re.search(r"^\s*set_env MODEL_TIER default", SETUP, flags=re.M)
    assert re.search(r"^\s*set_env OLLAMA_TIMEOUT_SECONDS 900", SETUP, flags=re.M)
    assert re.search(r"^\s*set_env WEB_HOST 127\.0\.0\.1", SETUP, flags=re.M)


def test_services_start_real_modules_and_write_only_to_data():
    for name, module in [
        ("ai-tutor-web.service", "tutor.app"),
        ("ai-tutor-telegram.service", "tutor.channels.telegram"),
    ]:
        service = unit(name)["Service"]
        assert service["ExecStart"] == f"/opt/ai-tutor/.venv/bin/python -m {module}"
        assert importlib.util.find_spec(module) is not None
        assert service["User"] == "tutor" and service["ProtectSystem"] == "strict"
        assert service["ReadWritePaths"] == "/opt/ai-tutor/data"


def test_bot_config_errors_do_not_restart_loop():
    from tutor.channels.telegram.__main__ import EX_CONFIG

    assert unit("ai-tutor-telegram.service")["Service"]["RestartPreventExitStatus"] == str(EX_CONFIG)


def test_ollama_stays_on_loopback_and_models_come_from_the_router():
    override = (DEPLOY / "systemd" / "ollama-override.conf").read_text(encoding="utf-8")
    assert 'OLLAMA_HOST=127.0.0.1:11434"' in override
    tiers = yaml.safe_load((ROOT / "config" / "model_router.yaml").read_text(encoding="utf-8"))["models"]["ollama"]
    assert set(tiers["default"].values()) == {"qwen2.5:7b", "llama3.2:3b", "nomic-embed-text"}  # what EC2 pulls
    assert 'tier="${tier:-default}"' in SETUP  # fallback when .env has no MODEL_TIER
    assert "model_router.yaml" in SETUP  # setup pulls what the router names, not a hard-coded list


def test_setup_makes_no_aws_calls_and_never_touches_credentials():
    commands = "\n".join(line for line in SETUP.lower().splitlines() if not line.lstrip().startswith("#"))
    for forbidden in ("aws ", "boto3", ".aws/", "aws_access_key", "aws_secret", "169.254.169.254"):
        assert forbidden not in commands


def test_tier_stays_configurable():
    assert 'if [[ -n "$TIER" ]]; then set_env MODEL_TIER "$TIER"; fi' in SETUP  # --tier wins over .env
    allowed = re.search(r'case "\$TIER" in ([\w|]+)\)', SETUP).group(1).split("|")
    assert set(allowed) == {tier.value for tier in ModelTier}


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_script_parses_under_bash():
    # via stdin: works for Git Bash, Linux bash and WSL's bash (which cannot open a Windows path)
    data = (DEPLOY / "setup.sh").read_bytes()  # bytes: text mode on Windows would add CRs
    result = subprocess.run(["bash", "-n"], input=data, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_shell_and_unit_files_are_checked_out_with_lf():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "eol=lf" in attributes  # git archive writes LF for deploy/, so bash and systemd can read it


def test_smoke_test_runs_from_the_project_folder(tmp_path, monkeypatch):
    """Live on EC2: started from /home/ubuntu, Strands could not read the folder and the test crashed."""
    spec = importlib.util.spec_from_file_location("smoke_turn", ROOT / "scripts" / "smoke_turn.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    seen = []

    async def fake_run(settings, answer, timeout):
        seen.append(Path.cwd())
        return 0

    monkeypatch.setattr(smoke, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    assert smoke.main([]) == 0
    assert seen == [ROOT]
