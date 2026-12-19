"""Robust JSON extraction from model output (small models sometimes wrap JSON in prose)."""

from __future__ import annotations

import json
from typing import Any


class ModelOutputError(ValueError):
    """Raised when model output does not contain the expected JSON object."""


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first top-level JSON object found in ``text``."""
    start = text.find("{")
    if start < 0:
        raise ModelOutputError("no JSON object in model output")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return _loads(text[start : index + 1])
    raise ModelOutputError("unterminated JSON object in model output")


def _loads(candidate: str) -> dict[str, Any]:
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ModelOutputError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(value, dict):
        raise ModelOutputError("model JSON is not an object")
    return value
