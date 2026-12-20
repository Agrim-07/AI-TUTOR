r"""Start (or stop) the tutor on this machine: the logic behind run.bat and stop.bat.

    run.bat                    web app (+ Telegram bot if TELEGRAM_BOT_TOKEN is set), tier from .env
    run.bat --demo             same, on a fresh empty demo database (data/demo/<time>/) for recording
    run.bat --tier small       override MODEL_TIER for this run
    run.bat --pull             also pull missing Ollama models for the tier (downloads several GB)
    run.bat --no-bot           never start the Telegram bot
    stop.bat                   stop only the processes run.bat started (PIDs in data/run_pids.json)

Checks, in order: .env exists (copied from .env.example on first run), Ollama answers (started with
`ollama serve` if installed but not running), the tier's models are pulled. Nothing is installed outside
the project folder: a missing Ollama or model is reported with the exact command to run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PID_FILE = PROJECT_ROOT / "data" / "run_pids.json"
PYTHON = sys.executable
NEW_WINDOW = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)  # Windows: each service gets its own window


def ensure_env_file() -> None:
    """First run: copy .env.example to .env (placeholders only; secrets are added by the user)."""
    env, example = PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.example"
    if not env.exists():
        shutil.copyfile(example, env)
        print("Created .env from .env.example (edit it to add a Telegram token or change the tier).")


def local_models(tier: str | None) -> tuple[Any, list[str]]:
    """Settings for this run and the Ollama model names its router needs (none for hosted providers)."""
    if tier:
        os.environ["MODEL_TIER"] = tier
    from tutor.app import DEFAULT_BACKEND, build_router
    from tutor.config.settings import Settings
    from tutor.llm.router import Job
    from tutor.llm.routing_provider import KNOWN_PREFIXES, LOCAL_BACKENDS, split_model_id

    settings = Settings()  # reads .env plus the overrides above
    router = build_router(settings)
    names = set()
    for job in Job:
        prefix, bare = split_model_id(router.model_for(job), list(KNOWN_PREFIXES))
        if (prefix or DEFAULT_BACKEND[settings.model_provider]) in LOCAL_BACKENDS:
            names.add(bare)
    return settings, sorted(names)


def ollama_tags(host: str) -> set[str] | None:
    """Model names Ollama has pulled, or None if it does not answer."""
    try:
        response = httpx.get(f"{host}/api/tags", timeout=3)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    names = set()
    for model in response.json().get("models", []):
        name = model.get("name", "")
        names.update({name, name.removesuffix(":latest")})
    return names


def ensure_ollama(host: str) -> set[str]:
    """Return pulled models; start `ollama serve` if Ollama is installed but not running."""
    tags = ollama_tags(host)
    if tags is not None:
        return tags
    exe = shutil.which("ollama")
    if exe is None:
        raise SystemExit(
            "Ollama is not running and not installed. Install it from https://ollama.com/download "
            "(outside this project folder, so run.bat does not do it), then run run.bat again."
        )
    print("Starting Ollama (ollama serve) in its own window...")
    subprocess.Popen([exe, "serve"], creationflags=NEW_WINDOW)
    for _ in range(30):
        time.sleep(1)
        if (tags := ollama_tags(host)) is not None:
            return tags
    raise SystemExit(f"Ollama did not answer at {host} within 30 s")


def ensure_models(needed: list[str], pulled: set[str], pull: bool) -> None:
    """Report (or with --pull, download) models the tier needs."""
    missing = [m for m in needed if m not in pulled]
    if not missing:
        return
    if not pull:
        commands = "\n".join(f"  ollama pull {m}" for m in missing)
        raise SystemExit(f"Missing Ollama models for this tier:\n{commands}\nRun those, or run.bat --pull")
    for model in missing:
        print(f"Pulling {model} (large download)...")
        subprocess.run(["ollama", "pull", model], check=True)


def start(args: argparse.Namespace) -> None:
    """Claim the PID file first, so two run.bat started together cannot both launch a bot and a web app."""
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with PID_FILE.open("x", encoding="utf-8") as claim:
            claim.write("{}")
    except FileExistsError:
        raise SystemExit(
            "The tutor seems to be running already (data/run_pids.json exists). Run stop.bat first."
        ) from None
    try:
        _launch(args)
    finally:
        if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8") == "{}":
            PID_FILE.unlink()  # a check failed before anything was started


def _launch(args: argparse.Namespace) -> None:
    """Checks, optional demo database, then the web app and (if configured) the bot."""
    ensure_env_file()
    env = dict(os.environ)
    if args.demo:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from fresh_demo import create, demo_env

        folder = create(datetime.now().strftime("demo-%Y%m%d-%H%M%S"))
        overrides = demo_env(folder, args.tier)
        os.environ.update(overrides)
        env.update(overrides)
        print(f"Fresh demo database: {folder / 'tutor.db'}")
    elif args.tier:
        env["MODEL_TIER"] = args.tier
    settings, needed = local_models(args.tier)
    if needed:
        ensure_models(needed, ensure_ollama(settings.ollama_host), args.pull)
    pids = {"web": subprocess.Popen([PYTHON, "-m", "tutor.app"], env=env, creationflags=NEW_WINDOW).pid}
    bot, bot_log = None, settings.data_dir / "logs" / "telegram.log"
    log_offset = bot_log.stat().st_size if bot_log.exists() else 0
    if settings.telegram_bot_token is not None and not args.no_bot:
        bot = subprocess.Popen([PYTHON, "-m", "tutor.channels.telegram"], env=env, creationflags=NEW_WINDOW)
        pids["telegram"] = bot.pid
    PID_FILE.write_text(json.dumps(pids), encoding="utf-8")
    url = f"http://{settings.web_host}:{settings.web_port}/"
    for _ in range(90):
        try:
            if httpx.get(url + "api/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(1)
    else:
        print("The web app has not answered yet; check its window for errors.")
    bot_status = wait_for_bot(bot, bot_log, log_offset) if bot else "off"
    print(f"Web app: {url}  |  Telegram bot: {bot_status}")
    print("Stop everything with stop.bat")
    if not args.no_browser:
        webbrowser.open(url)


def wait_for_bot(bot: subprocess.Popen[bytes], log_file: Path, offset: int, seconds: int = 30) -> str:
    """What the bot really did: polling, stopped, or still connecting (read from its log)."""
    for _ in range(seconds):
        log = b""
        if log_file.exists():
            data = log_file.read_bytes()
            log = data[offset:] if len(data) >= offset else data  # a smaller file was rotated
        if bot.poll() is not None:
            return f"NOT RUNNING (it stopped; see {log_file})"
        if b"telegram bot polling as" in log:
            return "running"
        time.sleep(1)
    return f"still connecting (see {log_file})"


def stop() -> None:
    """Stop only the processes start() recorded (and their child processes)."""
    if not PID_FILE.exists():
        print("Nothing to stop (no data/run_pids.json).")
        return
    pids = json.loads(PID_FILE.read_text(encoding="utf-8"))
    for name, pid in pids.items():
        if os.name == "nt":
            result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
            print(f"{name} (PID {pid}): {'stopped' if result.returncode == 0 else 'was not running'}")
        else:
            try:
                os.kill(pid, 15)
                print(f"{name} (PID {pid}): stopped")
            except ProcessLookupError:
                print(f"{name} (PID {pid}): was not running")
    PID_FILE.unlink()
    print("Ollama is left running (it may be serving other apps); quit it from its tray icon if you like.")


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and start or stop."""
    parser = argparse.ArgumentParser(description="Start or stop the tutor (see run.bat / stop.bat).")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--demo", action="store_true", help="use a fresh, empty demo database")
    parser.add_argument("--tier", choices=["small", "default", "quality"])
    parser.add_argument("--pull", action="store_true", help="pull missing Ollama models (large downloads)")
    parser.add_argument("--no-bot", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    stop() if args.stop else start(args)


if __name__ == "__main__":
    main()
