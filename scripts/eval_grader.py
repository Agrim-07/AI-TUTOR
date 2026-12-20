r"""Run the hand-written grading evaluation set against the LIVE assessor model and report accuracy.

Usage:  .venv\\Scripts\\python.exe scripts\\eval_grader.py [--tier default] [--assessor-model llama3.1:8b]
        [--json out.json]
Reports accuracy, per-answer latency (after a warm-up call, so model load time is reported separately)
and memory pressure (Ollama's loaded size / VRAM share, and free system RAM).
Unit tests never call this; it needs a running Ollama with the models pulled.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

from tutor.app import build_llm, build_router
from tutor.assessment.assessor import Assessor
from tutor.config.settings import ModelTier, get_settings
from tutor.domain.models import CheckQuestion, ConceptRubric
from tutor.llm.base import LLMError
from tutor.llm.router import Job, ModelRouter

EVAL = Path(__file__).resolve().parents[1] / "tests" / "eval"
CASES = {"main": EVAL / "grading_cases.json", "holdout": EVAL / "grading_holdout.json"}
GB = 1024**3


class _AssessorOverride:
    """Router view that swaps only the assessment model (the experiment variable)."""

    def __init__(self, router: ModelRouter, model_id: str) -> None:
        self._router = router
        self._model_id = model_id

    def model_for(self, job: Job) -> str:
        return self._model_id if job is Job.ASSESSMENT else self._router.model_for(job)


def free_ram_gb() -> float | None:
    """Available physical memory on Windows (None elsewhere)."""
    if sys.platform != "win32":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / GB


async def loaded_models(host: str) -> list[dict]:
    """Ollama's view of loaded models (size and VRAM share)."""
    async with httpx.AsyncClient(base_url=host, timeout=10) as client:
        models = (await client.get("/api/ps")).json().get("models", [])
    return [
        {"model": m["name"], "size_gb": round(m["size"] / GB, 2), "vram_gb": round(m.get("size_vram", 0) / GB, 2)}
        for m in models
    ]


def expected_ideas(answer: dict, count: int) -> set[int]:
    """Ideas the answer shows: labelled for partial answers, all for 'understood', none for 'misunderstood'."""
    return set(answer.get("shows", range(count) if answer["label"] == "understood" else ()))


async def run(tier: str, assessor_model: str | None, case_set: str = "main") -> dict:
    """Grade every answer in the set; print one line per answer and a summary; return the summary."""
    settings = get_settings().model_copy(update={"model_tier": ModelTier(tier)})
    router = build_router(settings)
    view = _AssessorOverride(router, assessor_model) if assessor_model else router
    model = view.model_for(Job.ASSESSMENT)
    assessor = Assessor(build_llm(settings), view)  # type: ignore[arg-type]
    cases = json.loads(CASES[case_set].read_text(encoding="utf-8"))
    ram_before = free_ram_gb()

    first = cases[0]
    warm_q = CheckQuestion("warm", "short", first["question"], ConceptRubric(tuple(first["required_ideas"])))
    started = time.perf_counter()
    await assessor.grade(warm_q, first["answers"][0]["text"])
    cold_seconds = time.perf_counter() - started

    total = correct = errors = wrongly_credited = missed = ideas = 0
    latencies: list[float] = []
    for case in cases:
        question = CheckQuestion(
            case["id"],
            "short",
            case["question"],
            ConceptRubric(tuple(case["required_ideas"]), tuple(case["misconceptions"])),
        )
        for answer in case["answers"]:
            started = time.perf_counter()
            try:
                result = await assessor.grade(question, answer["text"])
                got, shown = result.verdict.value, {i for i, j in enumerate(result.judgements) if j.present}
            except LLMError as exc:  # one failed call is a wrong answer, not the end of the run
                got, errors, shown = f"ERROR ({exc})", errors + 1, set()
            latencies.append(time.perf_counter() - started)
            ok = got == answer["label"]
            expected = expected_ideas(answer, len(case["required_ideas"]))
            ideas += len(case["required_ideas"])
            wrongly_credited, missed = wrongly_credited + len(shown - expected), missed + len(expected - shown)
            total, correct = total + 1, correct + ok
            print(
                f"{'OK ' if ok else 'BAD'} {case['id']:<28} expected={answer['label']:<18} "
                f"got={got:<18} "
                f"ideas expected={sorted(expected)} got={sorted(shown)} {latencies[-1]:5.1f}s",
                flush=True,
            )
    summary = {
        "assessor_model": model,
        "accuracy": f"{correct}/{total}",
        "accuracy_pct": round(100 * correct / total),
        "ideas_right": f"{ideas - wrongly_credited - missed}/{ideas}",
        "ideas_wrongly_credited": wrongly_credited,
        "ideas_missed": missed,
        "model_call_errors": errors,
        "first_call_incl_load_s": round(cold_seconds, 1),
        "median_latency_s": round(statistics.median(latencies), 1),
        "max_latency_s": round(max(latencies), 1),
        "loaded_models": await loaded_models(settings.ollama_host),
        "free_ram_gb_before": round(ram_before, 1) if ram_before is not None else None,
        "free_ram_gb_after": round(r, 1) if (r := free_ram_gb()) is not None else None,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", default="default", choices=[t.value for t in ModelTier])
    parser.add_argument("--assessor-model", help="override only the assessor model, e.g. llama3.1:8b")
    parser.add_argument("--set", default="main", choices=list(CASES), help="which labelled answers to grade")
    parser.add_argument("--json", type=Path, help="also write the summary to this file")
    args = parser.parse_args()
    result = asyncio.run(run(args.tier, args.assessor_model, args.set))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
