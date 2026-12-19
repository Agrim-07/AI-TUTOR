"""Deterministic syllabus parser for the common Indian university format.

Handles headings like "UNIT I: Introduction (8 Hours)", "Module 2 - Memory", topics
separated by commas/semicolons/bullets, and "Topic: sub1, sub2" groupings. When it finds
no units, the caller falls back to LLM extraction (tutor.ingestion.topic_extractor).
"""

from __future__ import annotations

import re

from tutor.ingestion.syllabus_model import ParsedSyllabus, ParsedTopic, ParsedUnit

UNIT_HEADING = re.compile(
    r"^\s*(?:unit|module|chapter|part)\s*[-\u2013:]?\s*([ivxlc]+|\d+)\b[\s.:\-\u2013)]*(.*)$", re.IGNORECASE
)
WEIGHT = re.compile(r"[\(\[]\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|lectures?|l|marks?|periods?)\s*[\)\]]", re.IGNORECASE)
REFERENCE_HEADING = re.compile(r"^\s*(text\s*books?|reference\s*books?|references|suggested\s*readings?)\b", re.I)
STOP_HEADING = re.compile(r"^\s*(course\s*outcomes?|course\s*objectives?|assessment|evaluation|note\b)", re.I)
TITLE_LINE = re.compile(r"^\s*(?:subject|course)\s*(?:title|name)?\s*[:\-]\s*(.+)$", re.I)
BULLET = re.compile(r"^\s*(?:[-*•▪◦]|\d+[.)])\s+")
MIN_TOPIC_CHARS = 3
MAX_TOPIC_CHARS = 120


def parse_syllabus(text: str) -> ParsedSyllabus:
    """Parse units, topics, subtopics and the reference-book list."""
    units: list[ParsedUnit] = []
    references: list[str] = []
    title = ""
    body: list[str] = []
    mode = "preamble"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if mode == "preamble" and not title and (match := TITLE_LINE.match(line)):
            title = match.group(1).strip()
        if heading := UNIT_HEADING.match(line):
            _close_unit(units, body)
            units.append(_open_unit(heading.group(1), heading.group(2)))
            body, mode = [], "unit"
        elif REFERENCE_HEADING.match(line):
            _close_unit(units, body)
            body, mode = [], "references"
        elif STOP_HEADING.match(line):
            _close_unit(units, body)
            body, mode = [], "ignore"
        elif mode == "unit":
            body.append(line)
        elif mode == "references":
            references.append(BULLET.sub("", line))
    _close_unit(units, body)
    return ParsedSyllabus(units=[u for u in units if u.topics], references=references, title=title)


def _open_unit(number: str, rest: str) -> ParsedUnit:
    weight = WEIGHT.search(rest)
    title = WEIGHT.sub("", rest).strip(" :-\u2013.") or f"Unit {number.upper()}"
    return ParsedUnit(title=title, weight_hint=float(weight.group(1)) if weight else None)


def _close_unit(units: list[ParsedUnit], body: list[str]) -> None:
    if units and body:
        units[-1].topics.extend(_parse_topics(body))


def _parse_topics(lines: list[str]) -> list[ParsedTopic]:
    """Split unit body into topics; 'Topic: a, b' becomes a topic with subtopics."""
    segments: list[str] = []
    for line in lines:
        segments.extend(part for part in re.split(r";|(?<=\.)\s+(?=[A-Z])", BULLET.sub("", line)) if part.strip())
    topics: list[ParsedTopic] = []
    for segment in segments:
        head, sep, tail = segment.partition(":")
        if sep and tail.strip() and len(head) <= MAX_TOPIC_CHARS // 2:
            topics.append(ParsedTopic(_clean(head), [_clean(s) for s in _split_items(tail) if _ok(s)]))
        else:
            topics.extend(ParsedTopic(_clean(item)) for item in _split_items(segment) if _ok(item))
    return [t for t in topics if _ok(t.title)]


def _split_items(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    items, depth, current = [], 0, []
    for char in text:
        depth += char == "("
        depth -= char == ")"
        if char == "," and depth == 0:
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    items.append("".join(current))
    return items


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" .,-\u2013")[:MAX_TOPIC_CHARS]


def _ok(text: str) -> bool:
    return len(_clean(text)) >= MIN_TOPIC_CHARS
