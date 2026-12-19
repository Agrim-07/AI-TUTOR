"""Split extracted question-paper text into questions with metadata. Pure code, no model calls.

Handles the common Indian university and GATE layouts:
- question starts such as 'Q1.', 'Q.1', 'Q 1)', '1.', '2)' and 'Question 3';
- lettered or roman sub-parts '(a)', 'b)', '(ii)', each emitted as its own question ('2(a)');
- GATE options '(A)'-'(D)', kept inside the question;
- marks given per question ('[5]', '(5 marks)', '5M') or per section ('carry two marks each',
  '5 marks each', 'Each question carries 10 marks').

Extraction is never perfect, so the learner reviews and corrects the list before mapping (spec step 2).
Paper text is untrusted data: it is only parsed, never followed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MIN_QUESTION_WORDS = 2
_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10, "fifteen": 15}

_LABELLED_CODE = re.compile(
    r"(?:subject|course|paper)\s*code\s*[:\-]?\s*([A-Z]{1,6}[\s\-]?\d{2,4}[A-Z]?)", re.IGNORECASE
)
_BARE_CODE = re.compile(r"\b([A-Z]{2,5})[\s\-]?(\d{3,4})\b")
_YEAR = re.compile(r"\b(19[5-9]\d|20\d\d)\b")
_EXAMS = (
    ("GATE", re.compile(r"\bGATE\b")),
    ("SSC CGL", re.compile(r"\bSSC\s*CGL\b", re.IGNORECASE)),
    ("CAT", re.compile(r"\bCAT\b")),
    ("End Semester", re.compile(r"\bend[\s\-]*sem(?:ester)?\b", re.IGNORECASE)),
    ("Mid Semester", re.compile(r"\bmid[\s\-]*sem(?:ester)?\b", re.IGNORECASE)),
)

_MAIN = re.compile(r"^\s*(?:Q(?:uestion)?\s*\.?\s*(\d{1,3})\s*[.):\-]?|(\d{1,3})\s*[.)])\s+(.*)$", re.IGNORECASE)
_PART = re.compile(r"^\s*\(?([a-h]|i{1,3}|iv|v|vi{0,3}|ix|x)\)\s+(.*)$")
_OPTION = re.compile(r"^\s*\(?[A-D]\)\s+")
_QUESTION_MARKS = re.compile(r"[\[(]\s*(\d{1,2})\s*(?:marks?|m)?\s*[\])]\s*$|\b(\d{1,2})\s*(?:marks?|M)\s*\.?\s*$")
_SECTION_MARKS = re.compile(
    r"(?:carr(?:y|ies)|of)\s+(one|two|three|four|five|six|ten|fifteen|\d{1,2})\s+marks?\s+each"
    r"|\b(\d{1,2})\s+marks?\s+each\b"
    r"|\(\s*each\s+(?:question\s+)?carries\s+(\d{1,2})\s+marks?\s*\)"
    r"|each\s+(?:question|part)\s+carries\s+(\d{1,2})\s+marks?",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^\s*(?:SECTION|PART)\s+[A-Z0-9]{1,3}\b", re.IGNORECASE)
_INSTRUCTION = re.compile(r"^(attempt|answer|do|solve|write)\b.*\b(any|all|following|parts?)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PaperMetadata:
    """What the header says about the paper (any field may be missing)."""

    source_code: str = ""
    exam: str = ""
    year: int | None = None


@dataclass
class RawQuestion:
    """A question as extracted, before review."""

    number: str
    text: str
    marks: int | None = None


@dataclass
class _Open:
    number: str
    lines: list[str] = field(default_factory=list)
    marks: int | None = None
    parts: list[RawQuestion] = field(default_factory=list)


def split_paper(text: str) -> tuple[PaperMetadata, list[RawQuestion]]:
    """Metadata from the header plus the list of questions, in paper order."""
    lines = [line.rstrip() for line in text.replace("\r", "").split("\n")]
    first = next((i for i, line in enumerate(lines) if _MAIN.match(line)), len(lines))
    metadata = _metadata("\n".join(lines[: max(first, 15)]))
    return metadata, _questions(lines, first)


def _metadata(header: str) -> PaperMetadata:
    code = ""
    if labelled := _LABELLED_CODE.search(header):
        code = labelled.group(1)
    else:
        for match in _BARE_CODE.finditer(header):
            if not _YEAR.fullmatch(match.group(2)):
                code = match.group(0)
                break
    code = re.sub(r"[\s\-]+", " ", code.upper()).strip()
    code = re.sub(r"^([A-Z]+)(\d)", r"\1 \2", code)  # 'TCS514' and 'TCS-514' both become 'TCS 514'
    exam = next((name for name, pattern in _EXAMS if pattern.search(header)), "")
    year = _YEAR.search(header)
    return PaperMetadata(code, exam, int(year.group(1)) if year else None)


def _questions(lines: list[str], start: int) -> list[RawQuestion]:
    out: list[RawQuestion] = []
    section_marks: int | None = None
    current: _Open | None = None
    part: RawQuestion | None = None

    def close() -> None:
        nonlocal current, part
        if current is not None:
            if part is not None:
                current.parts.append(part)
            out.extend(_finish(current, section_marks))
        current, part = None, None

    for index, line in enumerate(lines):
        if not line.strip():
            continue
        if _HEADING.match(line):  # 'SECTION B (5 marks each)' ends the open question and resets marks
            close()
            section_marks = _section_marks(line)
            continue
        if (marks := _section_marks(line)) is not None and "?" not in line:
            close()  # 'Q.1 - Q.5 carry one mark each' or 'Each question carries 10 marks'
            section_marks = marks
            continue
        if index < start:
            continue
        if main := _MAIN.match(line):
            close()
            current = _Open(main.group(1) or main.group(2))
            body, current.marks = _strip_marks(main.group(3))
            current.lines.append(body)
            continue
        if current is None:
            continue
        if (sub := _PART.match(line)) and not _OPTION.match(line):
            if part is not None:
                current.parts.append(part)
            body, marks = _strip_marks(sub.group(2))
            part = RawQuestion(f"{current.number}({sub.group(1)})", body, marks)
            continue
        body, marks = _strip_marks(line.strip())
        if part is not None:
            part.text = f"{part.text} {body}".strip()
            part.marks = part.marks or marks
        else:
            current.lines.append(body)
            current.marks = current.marks or marks
    close()
    return [q for q in out if len(q.text.split()) >= MIN_QUESTION_WORDS]


def _finish(current: _Open, section_marks: int | None) -> list[RawQuestion]:
    stem = " ".join(line for line in current.lines if line).strip()
    if not current.parts:
        return [RawQuestion(current.number, stem, current.marks or section_marks)]
    context = "" if (not stem or _INSTRUCTION.match(stem)) else stem
    return [
        RawQuestion(p.number, f"{context} {p.text}".strip(), p.marks or current.marks or section_marks)
        for p in current.parts
    ]


def _strip_marks(text: str) -> tuple[str, int | None]:
    match = _QUESTION_MARKS.search(text)
    if not match:
        return text.strip(), None
    return text[: match.start()].strip(), int(match.group(1) or match.group(2))


def _section_marks(line: str) -> int | None:
    match = _SECTION_MARKS.search(line)
    if not match:
        return None
    raw = next(g for g in match.groups() if g)
    return _WORD_NUMBERS.get(raw.lower()) or int(raw)
