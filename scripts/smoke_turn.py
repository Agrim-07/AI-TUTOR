"""Smoke test: one real onboarding -> teach -> check -> grade turn, timed, on a throwaway database.

Uses the real models and settings from .env (tier, provider, Strands) but a temporary database, so it
never touches real users. Run it after deploying, or before a demo:

    .venv/Scripts/python.exe scripts/smoke_turn.py                     (Windows, project folder)
    sudo -u tutor -H /opt/ai-tutor/.venv/bin/python /opt/ai-tutor/scripts/smoke_turn.py   (EC2)
    ... smoke_turn.py --tier default        (override the tier for this run only)

Exit code 0 = the turn completed; 1 = a step failed or took longer than --timeout seconds.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

from tutor.app import build_router, build_tutor
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.config.settings import PROJECT_ROOT, ModelTier, Settings
from tutor.llm.router import Job

ONBOARDING = ["", "yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics", "sample"]
GOOD_ANSWER = (
    "The operating system sits between programs and the hardware and shares out the CPU, memory and "
    "files so programs do not clash; without it every program would fight over the machine."
)


async def run(settings: Settings, answer: str, timeout: float) -> int:
    """Run the turn and print one line per step; return a process exit code."""
    router = build_router(settings)
    print(f"tier={settings.model_tier.value} provider={settings.model_provider.value}")
    print(f"teaching={router.model_for(Job.TEACHING)} assessment={router.model_for(Job.ASSESSMENT)}")
    tutor = build_tutor(settings)

    async def say(text: str) -> tuple[list[str | OutboundReply], float]:
        start = time.perf_counter()

        async def collect() -> list[str | OutboundReply]:
            return [part async for part in tutor.handle(InboundMessage("smoke_test_user", text))]

        parts = await asyncio.wait_for(collect(), timeout)
        return parts, time.perf_counter() - start

    try:
        for text in ONBOARDING:
            await say(text)
        taught, t_teach = await say("next")
        lesson = "".join(p for p in taught if isinstance(p, str))
        question = [p.text for p in taught if isinstance(p, OutboundReply)][-1]
        print(f"[{t_teach:5.1f}s] teach: {len(lesson.split())} words; check question: {question[:120]!r}")
        graded, t_grade = await say(answer)
        verdict = " ".join(p.text for p in graded if isinstance(p, OutboundReply))
        print(f"[{t_grade:5.1f}s] grade: {verdict.splitlines()[0] if verdict else '(no verdict)'}")
    except TimeoutError:
        print(f"FAILED: a step took longer than {timeout:.0f}s (is Ollama running? are the models pulled?)")
        return 1
    ok = bool(lesson.strip()) and "Verdict" in verdict
    print("OK" if ok else "FAILED: no lesson or no verdict")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the smoke test on a temporary database."""
    parser = argparse.ArgumentParser(description="One timed teach + grade turn on a throwaway database.")
    parser.add_argument("--tier", choices=[t.value for t in ModelTier], help="override MODEL_TIER for this run")
    parser.add_argument("--answer", default=GOOD_ANSWER, help="the student's answer to grade")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds allowed per step")
    args = parser.parse_args(argv)
    # Run from the project folder, as the services do: Strands looks in the current folder for tools, which
    # fails when it is a home folder the service user may not read.
    os.chdir(PROJECT_ROOT)
    with tempfile.TemporaryDirectory(prefix="tutor-smoke-") as tmp:
        overrides: dict[str, object] = {"sqlite_path": Path(tmp) / "smoke.db", "data_dir": Path(tmp)}
        if args.tier:
            overrides["model_tier"] = ModelTier(args.tier)
        settings = Settings(**overrides)
        return asyncio.run(run(settings, args.answer, args.timeout))


if __name__ == "__main__":
    sys.exit(main())
