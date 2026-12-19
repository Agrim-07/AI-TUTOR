"""LLM fallback for syllabi the deterministic parser cannot structure."""

from __future__ import annotations

from tutor.ingestion.syllabus_model import ParsedSyllabus, ParsedTopic, ParsedUnit
from tutor.llm.base import ChatMessage, LLMProvider, Role
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import Job, ModelRouter
from tutor.teaching.prompts import UNTRUSTED_NOTE

MAX_SYLLABUS_CHARS = 12000
MAX_UNITS = 12
MAX_TOPICS_PER_UNIT = 25

EXTRACT_SYSTEM = (
    "You convert a course syllabus into structure. Copy topic names from the syllabus; never invent topics. "
    'Reply with JSON only: {"units": [{"title": "...", "topics": [{"title": "...", "subtopics": ["..."]}]}], '
    '"references": ["book title and authors"]}. ' + UNTRUSTED_NOTE
)


class LLMTopicExtractor:
    """Uses the strong model; output is validated against the source text."""

    def __init__(self, llm: LLMProvider, router: ModelRouter) -> None:
        self._llm = llm
        self._router = router

    async def extract(self, text: str) -> ParsedSyllabus:
        """Return units/topics found in the text; topics not appearing in the text are dropped."""
        source = text[:MAX_SYLLABUS_CHARS]
        messages = [ChatMessage(Role.SYSTEM, EXTRACT_SYSTEM), ChatMessage(Role.USER, f"<source>{source}</source>")]
        raw = await self._llm.complete(self._router.model_for(Job.DEEP_ANALYSIS), messages, json_mode=True)
        data = extract_json_object(raw)
        units = [_unit(u, source.lower()) for u in data.get("units", [])[:MAX_UNITS] if isinstance(u, dict)]
        units = [u for u in units if u.topics]
        if not units:
            raise ModelOutputError("no topics found in syllabus")
        refs = [str(r) for r in data.get("references", []) if str(r).strip()]
        return ParsedSyllabus(units=units, references=refs)


def _unit(data: dict, source_lower: str) -> ParsedUnit:
    topics = []
    for item in data.get("topics", [])[:MAX_TOPICS_PER_UNIT]:
        title = str(item.get("title", "") if isinstance(item, dict) else item).strip()
        if not title or title.lower() not in source_lower:
            continue  # grounding: keep only topics that literally appear in the syllabus
        subs = item.get("subtopics", []) if isinstance(item, dict) else []
        topics.append(ParsedTopic(title, [s for s in map(str, subs) if s.strip().lower() in source_lower]))
    return ParsedUnit(title=str(data.get("title", "Unit")).strip() or "Unit", topics=topics)
