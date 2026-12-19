r"""Run the hand-written grading evaluation set against the LIVE assessor model and report accuracy.

Usage:  .venv\\Scripts\\python.exe scripts\\eval_grader.py [--tier default]
Unit tests never call this; it needs a running Ollama with the tier's models pulled.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from tutor.app import build_llm, build_router
from tutor.assessment.assessor import Assessor
from tutor.config.settings import ModelTier, get_settings
from tutor.domain.models import CheckQuestion, ConceptRubric

CASES = Path(__file__).resolve().parents[1] / "tests" / "eval" / "grading_cases.json"


async def run(tier: str) -> float:
    """Grade every answer in the set and print a confusion line per answer; return accuracy."""
    settings = get_settings().model_copy(update={"model_tier": ModelTier(tier)})
    assessor = Assessor(build_llm(settings), build_router(settings))
    total = correct = 0
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        question = CheckQuestion(
            case["id"],
            "short",
            case["question"],
            ConceptRubric(tuple(case["required_ideas"]), tuple(case["misconceptions"])),
        )
        for answer in case["answers"]:
            result = await assessor.grade(question, answer["text"])
            ok = result.verdict.value == answer["label"]
            total, correct = total + 1, correct + ok
            print(
                f"{'OK ' if ok else 'BAD'} {case['id']:<16} expected={answer['label']:<18} got={result.verdict.value}"
            )
    accuracy = correct / total
    print(f"accuracy: {correct}/{total} = {accuracy:.0%}")
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", default="default", choices=[t.value for t in ModelTier])
    asyncio.run(run(parser.parse_args().tier))
