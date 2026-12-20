import json
import math

import pytest

from fakes import ScriptedLLM
from tutor.assessment.assessor import Assessor
from tutor.assessment.rubric import decide_verdict, evidence_in_answer, mastery_score, place_evidence, verify_judgements
from tutor.domain.models import CheckQuestion, ConceptRubric, IdeaJudgement, Verdict
from tutor.llm.base import LLMError
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import ModelRouter
from tutor.teaching import prompts


@pytest.fixture
def router(settings):
    return ModelRouter.from_yaml(settings.model_router_file, "ollama", "default")


QUESTION = CheckQuestion(
    "q1",
    "short",
    "Why is a stack useful for undo?",
    ConceptRubric(("last action is undone first", "push and pop at one end"), ("stack is FIFO",)),
)


def test_evidence_must_come_from_answer():
    answer = "The newest edit gets reversed before older ones, like a pile of plates."
    assert evidence_in_answer("newest edit gets reversed before older ones", answer)
    assert not evidence_in_answer("elements are pushed onto the top", answer)
    assert not evidence_in_answer("", answer)


def test_unsupported_present_claims_are_dropped():
    judgements = [IdeaJudgement("a", True, "invented quote here"), IdeaJudgement("b", True, "plates")]
    checked = verify_judgements(judgements, "like a pile of plates")
    assert [j.present for j in checked] == [False, True]


def test_verdict_rules():
    both = (IdeaJudgement("a", True, "x"), IdeaJudgement("b", True, "y"))
    one = (IdeaJudgement("a", True, "x"), IdeaJudgement("b", False))
    none = (IdeaJudgement("a", False), IdeaJudgement("b", False))
    assert decide_verdict(both, None).verdict is Verdict.UNDERSTOOD
    assert decide_verdict(one, None).verdict is Verdict.PARTLY
    assert decide_verdict(none, None).verdict is Verdict.MISUNDERSTOOD
    assert decide_verdict(both, "thinks stacks are FIFO").verdict is Verdict.MISUNDERSTOOD
    assert mastery_score(decide_verdict(one, None)) == 0.5


def test_extract_json_handles_prose_and_escaped_quotes():
    assert extract_json_object('Sure! {"a": "say \\"hi\\" {x}"} done') == {"a": 'say "hi" {x}'}
    with pytest.raises(ModelOutputError):
        extract_json_object("no json here")


async def test_assessor_uses_a_different_model_from_writer(router):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "question": "Q?",
                    "required_ideas": ["the alpha concept explains growth", "the beta concept explains decay"],
                    "misconceptions": ["m"],
                }
            )
        ]
    )
    question = await Assessor(llm, router).make_question(
        "The alpha concept explains growth and the beta concept explains decay."
    )
    assert question.rubric.required_ideas == ("the alpha concept explains growth", "the beta concept explains decay")
    assert llm.calls[0][1] == "strands:llama3.2:3b"  # assessment runs as a Strands Agent (strands_jobs)


async def same_for_all(model_id, texts):
    return [[1.0] for _ in texts]


async def test_grade_accepts_own_wording_analogy(router):
    answer = "Think of a pile of plates: whatever you did most recently comes off first, always from the top."
    model_out = {
        "ideas": [
            {
                "idea": "last action is undone first",
                "present": True,
                "evidence": "whatever you did most recently comes off first",
            },
            {"idea": "push and pop at one end", "present": True, "evidence": "always from the top"},
        ],
        "misconception": None,
    }
    llm = ScriptedLLM([json.dumps(model_out)])
    llm.embed = same_for_all  # word-count vectors know no paraphrases; the real model keeps both credits
    result = await Assessor(llm, router).grade(QUESTION, answer)
    assert result.verdict is Verdict.UNDERSTOOD


async def test_grade_retries_once_on_bad_json(router):
    good = json.dumps({"ideas": [{"idea": "x", "present": False}], "misconception": None})
    result = await Assessor(ScriptedLLM(["oops", good]), router).grade(QUESTION, "no clue")
    assert result.verdict is Verdict.MISUNDERSTOOD


# ------------------------------------------------ item 2: meaning over wording; no invented misconceptions

IDEAS = QUESTION.rubric.required_ideas


def ideas(*present_with_evidence):
    """Model output: one entry per rubric idea; give evidence text for present ones, None for absent."""
    return [
        {"idea": idea, "present": ev is not None, "evidence": ev}
        for idea, ev in zip(IDEAS, present_with_evidence, strict=True)
    ]


async def test_full_credit_needs_no_single_idea_calls(router):
    first = {"ideas": ideas("newest change is undone first", "only at the top"), "misconception": None}
    llm = ScriptedLLM([json.dumps(first)])
    result = await Assessor(llm, router).grade(QUESTION, "The newest change is undone first, only at the top.")
    assert result.verdict is Verdict.UNDERSTOOD
    assert [kind for kind, *_ in llm.calls] == ["complete", "embed"]


def test_grader_prompt_asks_for_meaning_not_wording():
    assert "Synonyms, paraphrases" in prompts.GRADER_SYSTEM and "'clash' means 'conflict'" in prompts.GRADER_SYSTEM
    assert "misconception_evidence" in prompts.GRADER_SYSTEM


async def test_misconception_the_answer_does_not_state_is_dropped(router):
    # Seen live on llama3.2:3b: "oldest action is undone first" named for an answer saying the opposite.
    answer = "Because the last thing you did gets undone first."
    first = {
        "ideas": ideas("the last thing you did gets undone first", None),
        "misconception": "oldest action is undone first",
        "misconception_evidence": "the last thing you did gets undone first",  # same words that earned credit
    }
    no_quote = {**first, "misconception_evidence": None}
    for output in (first, no_quote):
        llm = ScriptedLLM([json.dumps(output)])
        result = await Assessor(llm, router).grade(QUESTION, answer)
        assert result.verdict is Verdict.PARTLY and result.misconception is None


async def test_a_stated_misconception_is_kept(router):
    answer = "A stack is FIFO, so undo removes the newest edit first."
    first = {
        "ideas": ideas("undo removes the newest edit first", None),
        "misconception": "stack is FIFO",
        "misconception_evidence": "A stack is FIFO",
    }
    llm = ScriptedLLM([json.dumps(first)])
    result = await Assessor(llm, router).grade(QUESTION, answer)
    assert result.verdict is Verdict.MISUNDERSTOOD and result.misconception == "stack is FIFO"


# ---------------------------------------------------------------- evidence must show the idea it is credited to

MOV_IDEAS = (
    "The instruction set defines how the microprocessor performs operations",
    "The `MOV` instruction moves data from one register to another",
    "Using the wrong register in the `MOV` instruction can result in incorrect data transfer",
)
MOV_ANSWER = "The instruction written and Register a will move to Register C instead of Register B"


async def test_mov_evidence_is_credited_to_the_idea_it_shows(router):
    """Live case, 20 Dec: the register quote was credited to 'the instruction set defines...'."""
    question = CheckQuestion("q", "short", "What if you used MOV to C instead of B?", ConceptRubric(MOV_IDEAS, ()))
    output = {
        "ideas": [
            {"idea": MOV_IDEAS[0], "present": True, "evidence": MOV_ANSWER},
            {"idea": MOV_IDEAS[1], "present": False, "evidence": None},
            {"idea": MOV_IDEAS[2], "present": False, "evidence": None},
        ]
    }
    result = await Assessor(ScriptedLLM([json.dumps(output)]), router).grade(question, MOV_ANSWER)
    assert [j.present for j in result.judgements] == [False, True, False]  # moved, not added
    assert result.judgements[1].evidence == MOV_ANSWER and result.verdict is Verdict.PARTLY


def test_paraphrased_evidence_stays_where_the_model_put_it():
    judgements = [
        IdeaJudgement("the least recently used page is evicted", True, "the one nobody touched gets kicked out"),
        IdeaJudgement("a page fault loads the page from disk", False),
    ]
    assert place_evidence(judgements) == judgements


async def test_misconception_must_be_quoted_from_this_answer_and_be_about_it(router):
    """Live case, 20 Dec: a rubric misconception was 'found' in an answer that never mentions it."""
    ideas = ("The device would not function", "No calculations could be performed")
    wrong = "The device would still work but slower"
    question = CheckQuestion("q", "short", "What if it could not process instructions?", ConceptRubric(ideas, (wrong,)))
    answer = "they process small amounts of data, and that becomes large when trillions of operations happen"

    async def named(quote, text=answer):
        output = {"ideas": [], "misconception": wrong, "misconception_evidence": quote}
        return (await Assessor(ScriptedLLM([json.dumps(output)]), router).grade(question, text)).misconception

    assert await named("small amounts of data") is None  # real words, but not about the misconception
    assert await named("the device would be slower") is None  # not in the answer
    assert await named("large amounts of small data") is None  # the right words, never said in this order
    stated = "I think the device would still work, only slower."
    assert await named("<student>the device would still work</student>", stated) == wrong  # tags copied by the model


async def test_each_uncredited_idea_is_checked_alone_and_only_fitting_quotes_count(router):
    """Live case, 20 Dec: the model credited only idea 1, with a quote that shows ideas 2 and 3."""
    question = CheckQuestion("q", "short", "What if you used MOV to C instead of B?", ConceptRubric(MOV_IDEAS, ()))
    answer = "Register A will move to Register C instead of Register B"
    llm = ScriptedLLM([json.dumps({"ideas": [{"idea": MOV_IDEAS[0], "present": True, "evidence": answer}]})])
    llm.idea_checks = {idea: json.dumps({"evidence": answer, "present": True}) for idea in MOV_IDEAS}  # says yes to all
    direction = {MOV_IDEAS[0]: 0.51, MOV_IDEAS[1]: 0.69, MOV_IDEAS[2]: 0.65, answer: 1.0}  # real similarities

    async def embed(model_id, texts):
        return [[direction[t], math.sqrt(1 - direction[t] ** 2)] for t in texts]

    llm.embed = embed
    result = await Assessor(llm, router).grade(question, answer)
    assert [j.present for j in result.judgements] == [False, True, True]
    assert result.verdict is Verdict.PARTLY
    asked = [messages[1].content for _, _, messages in llm.calls if messages[0].content == prompts.IDEA_SYSTEM]
    assert asked and all(sum(idea in text for idea in MOV_IDEAS) == 1 for text in asked)  # one idea per call


async def test_a_single_idea_call_must_quote_the_answer(router):
    llm = ScriptedLLM([json.dumps({"ideas": ideas("undone first", None)})])
    llm.idea_checks = {IDEAS[1]: json.dumps({"evidence": "push and pop at one end", "present": True})}
    llm.embed = same_for_all
    result = await Assessor(llm, router).grade(QUESTION, "The last edit is undone first.")
    assert [j.present for j in result.judgements] == [True, False]


async def test_without_embeddings_grading_falls_back_to_the_single_call(router):
    llm = ScriptedLLM([json.dumps({"ideas": ideas("undone first", None)})])
    llm.idea_checks = {IDEAS[1]: json.dumps({"evidence": "undone first", "present": True})}

    async def down(model_id, texts):
        raise LLMError("no embeddings")

    llm.embed = down
    result = await Assessor(llm, router).grade(QUESTION, "The last edit is undone first.")
    assert [j.present for j in result.judgements] == [True, False]  # no unchecked extra credit
