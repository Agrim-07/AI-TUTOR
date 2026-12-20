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


@pytest.mark.parametrize(
    ("exit_code", "new_log", "expected"),
    [(None, "telegram bot polling as @x", "running"), (1, "boom", "NOT RUNNING"), (None, "", "still connecting")],
)
def test_bot_status_is_what_the_bot_really_did(monkeypatch, tmp_path, exit_code, new_log, expected):
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    old = "telegram bot polling as @x (an earlier run)\n"
    log_file = tmp_path / "telegram.log"
    log_file.write_text(old + new_log, encoding="utf-8", newline="")
    bot = type("Bot", (), {"poll": lambda self: exit_code})()
    assert launch.wait_for_bot(bot, log_file, len(old)).startswith(expected)


def test_start_claims_the_pid_file_before_launching_and_releases_it_on_failure(monkeypatch, tmp_path):
    pid_file = tmp_path / "data" / "run_pids.json"
    monkeypatch.setattr(launch, "PID_FILE", pid_file)

    def failing_launch(args):
        with pytest.raises(SystemExit, match="already"):  # a second run.bat at the same moment
            launch.start(args)
        raise SystemExit("Ollama is not running")

    monkeypatch.setattr(launch, "_launch", failing_launch)
    with pytest.raises(SystemExit, match="Ollama"):
        launch.start(None)
    assert not pid_file.exists()
