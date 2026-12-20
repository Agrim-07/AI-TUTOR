"""Assessor: writes check questions from a chunk and grades answers for understanding."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import replace

from tutor.assessment.grounding import fallback_question, grounding_problems
from tutor.assessment.rubric import (
    cosine,
    decide_verdict,
    evidence_in_answer,
    place_evidence,
    quote_fits,
    quoted_verbatim,
    shared_words,
    verify_judgements,
)
from tutor.domain.models import CheckQuestion, ConceptRubric, GradeResult, IdeaJudgement
from tutor.llm.base import ChatMessage, LLMError, LLMProvider, Role
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import Job, ModelRouter
from tutor.teaching import prompts

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2
PROMPT_TAGS = re.compile(r"</?student>")  # the model sometimes copies the tags around the answer into a quote
QUESTION_ATTEMPTS = 3
NEAR_DUPLICATE = 0.6  # word-set overlap (Jaccard) above which a question counts as repeated
REPHRASED_FALLBACK = "Without looking back, and using a new example of your own: "


class Assessor:
    """Uses the 'assessment' model (a different family from the Writer in every tier)."""

    def __init__(self, llm: LLMProvider, router: ModelRouter) -> None:
        self._llm = llm
        self._router = router

    async def make_question(self, chunk_text: str, avoid: tuple[str, ...] = ()) -> CheckQuestion:
        """Generate one check question grounded in the chunk and different from `avoid` (P03).

        Falls back to an explain-it-back question; if even that was asked, rephrases it.
        """
        base = prompts.avoid_feedback(list(avoid))
        feedback = base
        for _ in range(QUESTION_ATTEMPTS):
            try:
                data = await self._ask_json(prompts.QUESTION_SYSTEM, prompts.question_prompt(chunk_text, feedback))
                question = _question_from_json(data)
            except ModelOutputError:
                continue
            problems = grounding_problems(question, chunk_text)
            if any(_too_similar(question.prompt, earlier) for earlier in avoid):
                problems.append("this question is the same as or a near-copy of one already asked")
            if not problems:
                return question
            logger.info("rejected check question: %s", "; ".join(problems))
            feedback = (base + "\n" if base else "") + "Your previous attempt was rejected: " + "; ".join(problems)
        question = fallback_question(uuid.uuid4().hex[:12], chunk_text)
        if any(_too_similar(question.prompt, earlier) for earlier in avoid):
            question = replace(question, prompt=REPHRASED_FALLBACK + question.prompt[0].lower() + question.prompt[1:])
        return question

    async def grade(self, question: CheckQuestion, answer: str) -> GradeResult:
        """Grade one answer: the model judges ideas, code verifies evidence and decides the verdict.

        One call judges the whole rubric and looks for misconceptions. Every idea it did not credit is then
        checked in a call of its own, because the small model often pins a quote on the wrong idea or stops
        after the first. Either way a quote counts only if it fits that idea (``_relevant``).
        """
        rubric = question.rubric
        data = await self._ask_json(
            prompts.GRADER_SYSTEM,
            prompts.grader_prompt(
                question.prompt, list(rubric.required_ideas), list(rubric.common_misconceptions), answer
            ),
        )
        judgements = _align_judgements(rubric.required_ideas, data.get("ideas", []))
        verified = list(verify_judgements(judgements, answer))
        dropped = [j.idea for j, v in zip(judgements, verified, strict=True) if j.present and not v.present]
        if dropped:
            logger.info("dropped %d 'present' judgements without evidence in the answer", len(dropped))
        verified, can_compare = await self._relevant(place_evidence(verified))
        # Without the fit check, single-idea calls give far too much credit (docs/GRADER_COMPARISON.md).
        if can_compare and not all(j.present for j in verified):
            alone = [j if j.present else await self._check_idea(question.prompt, answer, j.idea) for j in verified]
            verified, _ = await self._relevant(alone)
        attempted = data.get("not_an_answer") is not True
        misconception, quote = _supported_misconception(data, answer, verified)
        result = decide_verdict(tuple(verified), misconception, quote)
        return result if attempted else replace(result, attempted=False)

    async def _check_idea(self, prompt: str, answer: str, idea: str) -> IdeaJudgement:
        """Judge one idea on its own; an unreadable reply counts as not shown."""
        try:
            data = await self._ask_json(prompts.IDEA_SYSTEM, prompts.idea_prompt(prompt, answer, idea))
        except ModelOutputError:
            return IdeaJudgement(idea, False)
        quote = data.get("evidence")
        judgement = IdeaJudgement(idea, data.get("present") is True, str(quote) if quote else None)
        return verify_judgements([judgement], answer)[0]

    async def _relevant(self, judgements: list[IdeaJudgement]) -> tuple[list[IdeaJudgement], bool]:
        """Withdraw credit whose quote clearly fits another idea of the rubric better.

        Returns the judgements and whether the check could run. With a single idea there is nothing to
        compare with, so everything passes.
        """
        ideas = [j.idea for j in judgements]
        quotes = [j.evidence for j in judgements if j.present and j.evidence]
        if len(ideas) < 2 or not quotes:
            return judgements, True
        try:
            vectors = await self._llm.embed(self._router.model_for(Job.EMBEDDING), [*ideas, *quotes])
        except LLMError:
            logger.warning("embeddings unavailable: grading without the evidence fit check")
            return judgements, False
        by_quote = dict(zip(quotes, vectors[len(ideas) :], strict=True))
        checked = []
        for judgement in judgements:
            if judgement.present and judgement.evidence:
                quote = by_quote[judgement.evidence]
                similarity = {idea: cosine(quote, v) for idea, v in zip(ideas, vectors, strict=False)}
                if not quote_fits(judgement.idea, similarity):
                    logger.info("withdrew credit: the quote fits another idea better")
                    judgement = IdeaJudgement(judgement.idea, False, None)
            checked.append(judgement)
        return checked, True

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


def _question_from_json(data: dict) -> CheckQuestion:
    """Validate the model's question JSON and convert it to a CheckQuestion."""
    ideas = tuple(str(i).strip().rstrip(".") for i in data.get("required_ideas", []) if str(i).strip())[:4]
    prompt = str(data.get("question", "")).strip()
    if not prompt or not ideas:
        raise ModelOutputError("question or rubric missing")
    return CheckQuestion(
        question_id=uuid.uuid4().hex[:12],
        kind=str(data.get("kind", "short")),
        prompt=prompt,
        rubric=ConceptRubric(
            required_ideas=ideas,
            common_misconceptions=tuple(str(m).strip().rstrip(".") for m in data.get("misconceptions", []))[:2],
        ),
    )


def _supported_misconception(data: dict, answer: str, judgements: list[IdeaJudgement]) -> tuple[str | None, str | None]:
    """Keep a named misconception (and its quote) only if the student's own words state it.

    Small models invent misconceptions, even ones the answer contradicts ("oldest action undone first"
    for "the last thing you did gets undone first"). So the model must quote the answer word for word, the quote
    must be about the named misconception (share a content word with it), and it must not be the same words
    that earned credit for a required idea.
    """
    name = data.get("misconception")
    name = str(name).strip() if name else ""
    if not name or name.lower() in {"none", "null", "n/a"}:
        return None, None
    quote = PROMPT_TAGS.sub("", str(data.get("misconception_evidence") or "")).strip()
    if not quoted_verbatim(quote, answer) or not shared_words(quote, name):
        logger.info("dropped a misconception the answer does not state")
        return None, None
    credited = [j.evidence for j in judgements if j.present and j.evidence]
    if any(evidence_in_answer(quote, evidence) and evidence_in_answer(evidence, quote) for evidence in credited):
        logger.info("dropped a misconception quoted from words that earned credit")
        return None, None
    return name, quote


def _align_judgements(required: tuple[str, ...], raw_ideas: list) -> list[IdeaJudgement]:
    """Map model output back onto OUR rubric ideas (by text, else by position); missing ones count as not shown."""
    items = [item for item in raw_ideas if isinstance(item, dict)]
    by_text = {str(item.get("idea", "")).strip().lower(): item for item in items}
    results = []
    for position, idea in enumerate(required):
        item = by_text.get(idea.lower()) or (items[position] if position < len(items) else {})
        results.append(IdeaJudgement(idea, bool(item.get("present")), item.get("evidence")))
    return results


def _words(text: str) -> set[str]:
    return {w.strip(".,;:?!()'\"").lower() for w in text.split()} - {""}


def _too_similar(question: str, earlier: str) -> bool:
    """True for an identical question or a near-copy (P03: never repeat a question)."""
    a, b = _words(question), _words(earlier)
    return bool(a and b) and len(a & b) / len(a | b) >= NEAR_DUPLICATE
