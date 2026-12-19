import json

import pytest

from fakes import ScriptedLLM
from tutor.assessment.assessor import Assessor
from tutor.assessment.rubric import decide_verdict, evidence_in_answer, mastery_score, verify_judgements
from tutor.domain.models import CheckQuestion, ConceptRubric, IdeaJudgement, Verdict
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import ModelRouter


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
    result = await Assessor(ScriptedLLM([json.dumps(model_out)]), router).grade(QUESTION, answer)
    assert result.verdict is Verdict.UNDERSTOOD


async def test_grade_retries_once_on_bad_json(router):
    good = json.dumps({"ideas": [{"idea": "x", "present": False}], "misconception": None})
    result = await Assessor(ScriptedLLM(["oops", good]), router).grade(QUESTION, "no clue")
    assert result.verdict is Verdict.MISUNDERSTOOD
