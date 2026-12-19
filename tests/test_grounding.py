import json

from fakes import ScriptedLLM
from tutor.assessment.assessor import Assessor
from tutor.assessment.grounding import grounding_problems, idea_is_grounded, untaught_terms
from tutor.domain.models import CheckQuestion, ConceptRubric
from tutor.llm.router import ModelRouter

# The real chunk the 7B model wrote in the first live run.
CHUNK = (
    "Process scheduling is about deciding which process gets to use the CPU next.\n"
    "Good scheduling ensures that no process waits too long, and the system runs smoothly.\n"
    "Imagine three processes A, B and C. If the scheduler uses a First-Come, First-Served (FCFS) method, "
    "the order will be A, B, then C. This can lead to longer wait times for processes that come later."
)

# The ungrounded question llama3.2:3b produced in that run.
LIVE_BAD = {
    "question": "What would happen if the scheduler used a Round-Robin (RR) method instead of FCFS?",
    "required_ideas": ["The scheduler would give each process an equal time slice"],
}
GOOD = {
    "question": "Why can FCFS make a short process that arrives last wait a long time?",
    "required_ideas": ["FCFS runs processes in their arrival order", "later processes wait for earlier ones"],
}


def test_untaught_terms_catches_round_robin_but_not_fcfs():
    assert untaught_terms(LIVE_BAD["question"], CHUNK) == ["Round-Robin", "RR"]


def test_idea_grounding():
    assert idea_is_grounded("later processes wait for earlier ones", CHUNK)
    assert not idea_is_grounded("time quantum preemption context switch overhead", CHUNK)


def test_bare_label_ideas_are_rejected():
    q = CheckQuestion("q", "short", "Why FCFS?", ConceptRubric(("FCFS method",)))
    assert any("bare label" in p for p in grounding_problems(q, CHUNK))


def test_grounded_question_has_no_problems():
    q = CheckQuestion("q", "short", GOOD["question"], ConceptRubric(tuple(GOOD["required_ideas"])))
    assert grounding_problems(q, CHUNK) == []


async def test_assessor_retries_then_accepts_grounded_question(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "default")
    llm = ScriptedLLM([json.dumps(LIVE_BAD), json.dumps(GOOD)])
    question = await Assessor(llm, router).make_question(CHUNK)
    assert question.prompt == GOOD["question"]
    assert "rejected" in llm.calls[1][2][-1].content


async def test_assessor_falls_back_to_explain_it_back(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "default")
    question = await Assessor(ScriptedLLM([json.dumps(LIVE_BAD)] * 3), router).make_question(CHUNK)
    assert question.prompt.startswith("In your own words")
    assert all(idea in CHUNK for idea in question.rubric.required_ideas)


def test_fallback_skips_label_sentences_and_headings():
    from tutor.assessment.grounding import fallback_question

    chunk = (
        "The core idea is Deadlocks in Operating Systems. A deadlock happens when two or more processes are "
        "waiting for each other to release resources, creating a loop where no process can continue.\n\n"
        "Why it matters: Deadlocks can freeze systems."
    )
    [idea] = fallback_question("q", chunk).rubric.required_ideas
    assert idea.startswith("A deadlock happens when two or more processes")

    headed = "Core idea: A stack stores items so that the last item added is the first one removed."
    [idea] = fallback_question("q", headed).rubric.required_ideas
    assert idea.startswith("A stack stores items")
