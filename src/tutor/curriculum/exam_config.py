"""Load exam curricula from YAML files in config/exams (adding an exam = adding a file)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from tutor.curriculum.base import MarkingPattern
from tutor.domain.models import normalize_subject_code
from tutor.ingestion.syllabus_model import ParsedSyllabus, ParsedTopic, ParsedUnit


class ExamConfigError(ValueError):
    """Raised when an exam config file is malformed."""


@dataclass(frozen=True)
class ExamConfig:
    """One exam/stage loaded from YAML."""

    code: str
    exam: str
    stage: str
    aliases: tuple[str, ...]
    pattern: MarkingPattern
    syllabus: ParsedSyllabus


def load_exam_config(path: Path) -> ExamConfig:
    """Parse and validate one exam YAML file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        units = [
            ParsedUnit(
                title=u["title"],
                weight_hint=u.get("weight_hint"),
                topics=[ParsedTopic(t["title"], list(t.get("subtopics", []))) for t in u["topics"]],
            )
            for u in data["units"]
        ]
        pattern = data["pattern"]
        return ExamConfig(
            code=normalize_subject_code(data["code"]),
            exam=data["exam"],
            stage=data["stage"],
            aliases=tuple(a.lower() for a in data.get("aliases", [])),
            pattern=MarkingPattern(
                description=pattern["description"].strip(),
                mark_bands=tuple(pattern.get("mark_bands", (1, 2))),
                negative_marking=bool(pattern.get("negative_marking", False)),
            ),
            syllabus=ParsedSyllabus(units=units, references=list(data.get("references", [])), title=data["code"]),
        )
    except (KeyError, TypeError) as exc:
        raise ExamConfigError(f"{path.name}: missing or invalid field {exc}") from exc


class ExamCatalog:
    """All configured exams, matched by code or alias."""

    def __init__(self, configs: list[ExamConfig]) -> None:
        self._configs = configs

    @classmethod
    def from_dir(cls, directory: Path) -> ExamCatalog:
        """Load every *.yaml file in the directory."""
        return cls([load_exam_config(p) for p in sorted(directory.glob("*.yaml"))])

    def find(self, name: str) -> ExamConfig | None:
        """Match a user's exam answer ('GATE CSE', 'gate cs') to a config."""
        wanted = " ".join(name.lower().replace("-", " ").split())
        for config in self._configs:
            if wanted == config.code.lower() or wanted in config.aliases:
                return config
        return None
