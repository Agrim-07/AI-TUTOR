"""Assessor: writes check questions from a chunk and grades answers for understanding."""

from __future__ import annotations

import logging
import uuid

from tutor.assessment.rubric import decide_verdict, verify_judgements
from tutor.domain.models import CheckQuestion, ConceptRubric, GradeResult, IdeaJudgement
from tutor.llm.base import ChatMessage, LLMProvider, Role
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import Job, ModelRouter
from tutor.teaching import prompts

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2


class Assessor:
    """Uses the 'assessment' model (a different family from the Writer in every tier)."""

    def __init__(self, llm: LLMProvider, router: ModelRouter) -> None:
        self._llm = llm
        self._router = router

    async def make_question(self, chunk_text: str) -> CheckQuestion:
        """Generate one check question whose rubric comes only from the chunk."""
        data = await self._ask_json(prompts.QUESTION_SYSTEM, prompts.question_prompt(chunk_text))
        ideas = tuple(str(i).strip() for i in data.get("required_ideas", []) if str(i).strip())[:4]
        question = str(data.get("question", "")).strip()
        if not question or not ideas:
            raise ModelOutputError("question or rubric missing")
        return CheckQuestion(
            question_id=uuid.uuid4().hex[:12],
            kind=str(data.get("kind", "short")),
            prompt=question,
            rubric=ConceptRubric(
                required_ideas=ideas,
                common_misconceptions=tuple(str(m) for m in data.get("misconceptions", []))[:2],
            ),
        )

    async def grade(self, question: CheckQuestion, answer: str) -> GradeResult:
        """Grade one answer: model judges ideas, code verifies evidence and decides the verdict."""
        rubric = question.rubric
        data = await self._ask_json(
            prompts.GRADER_SYSTEM,
            prompts.grader_prompt(
                question.prompt, list(rubric.required_ideas), list(rubric.common_misconceptions), answer
            ),
        )
        judgements = _align_judgements(rubric.required_ideas, data.get("ideas", []))
        misconception = data.get("misconception")
        misconception = str(misconception).strip() if misconception else None
        return decide_verdict(verify_judgements(judgements, answer), misconception)

    async def _ask_json(self, system: str, user: str) -> dict:
        model = self._router.model_for(Job.ASSESSMENT)
        messages = [ChatMessage(Role.SYSTEM, system), ChatMessage(Role.USER, user)]
        last_error: Exception | None = None
        for _ in range(MAX_ATTEMPTS):
            raw = await self._llm.complete(model, messages, temperature=0.1, json_mode=True)
            try:
                return extract_json_object(raw)
            except ModelOutputError as exc:
                last_error = exc
                logger.warning("assessor returned unparseable JSON; retrying")
        raise ModelOutputError(str(last_error))


def _align_judgements(required: tuple[str, ...], raw_ideas: list) -> list[IdeaJudgement]:
    """Map model output back onto OUR rubric ideas (by text, else by position); missing ones count as not shown."""
    items = [item for item in raw_ideas if isinstance(item, dict)]
    by_text = {str(item.get("idea", "")).strip().lower(): item for item in items}
    results = []
    for position, idea in enumerate(required):
        item = by_text.get(idea.lower()) or (items[position] if position < len(items) else {})
        results.append(IdeaJudgement(idea, bool(item.get("present")), item.get("evidence")))
    return results
