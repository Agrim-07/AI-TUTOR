"""run.bat / stop.bat logic (scripts/launch.py): model discovery and stopping only what was started."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("launch", ROOT / "scripts" / "launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("MODEL_TIER", "MODEL_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def test_small_tier_needs_exactly_its_local_models(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    _, models = launch.local_models("small")
    assert models == ["llama3.2:3b", "nomic-embed-text", "qwen2.5:3b"]


def test_missing_models_are_reported_with_the_pull_command():
    with pytest.raises(SystemExit) as info:
        launch.ensure_models(["qwen2.5:3b", "llama3.2:3b"], {"qwen2.5:3b"}, pull=False)
    assert "ollama pull llama3.2:3b" in str(info.value) and "qwen2.5:3b" not in str(info.value)


def test_stop_kills_only_recorded_pids(monkeypatch, tmp_path):
    pid_file = tmp_path / "run_pids.json"
    pid_file.write_text(json.dumps({"web": 111, "telegram": 222}))
    monkeypatch.setattr(launch, "PID_FILE", pid_file)
    killed = []
    monkeypatch.setattr(launch.os, "name", "nt")
    monkeypatch.setattr(
        launch.subprocess, "run", lambda cmd, **kw: killed.append(cmd) or type("R", (), {"returncode": 0})()
    )
    launch.stop()
    assert killed == [["taskkill", "/PID", "111", "/T", "/F"], ["taskkill", "/PID", "222", "/T", "/F"]]
    assert not pid_file.exists()


def test_start_refuses_when_already_running(monkeypatch, tmp_path):
    pid_file = tmp_path / "run_pids.json"
    pid_file.write_text("{}")
    monkeypatch.setattr(launch, "PID_FILE", pid_file)
    with pytest.raises(SystemExit, match=r"stop\.bat"):
        launch.start(launch.argparse.Namespace(demo=False, tier=None, pull=False, no_bot=False, no_browser=True))
