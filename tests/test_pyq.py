"""Stage 6: PYQ mapper. Splitting, OCR plumbing, de-duplication, scope mapping, review, PDFs, solutions.

Every model call is scripted (no Ollama); OCR is a fake engine (no RapidOCR model is loaded here).
"""

import io
import json
import re
from pathlib import Path

import pytest
from pypdf import PdfReader
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from fakes import RecordingJobRunner
from tutor.app import build_tutor
from tutor.channels.base import InboundMessage, OutboundReply
from tutor.core.export_service import ExportKind
from tutor.domain.models import Concept, SubjectRef
from tutor.ingestion.text_extract import ExtractionError, extract
from tutor.llm.base import LLMProvider
from tutor.llm.router import ModelRouter
from tutor.pyq.dedup import group_duplicates
from tutor.pyq.mapper import MappingUnavailableError, PYQMapper
from tutor.pyq.ocr import OcrEngine, boxes_to_text
from tutor.pyq.solutions import MarkBandError, MarkBands, SolutionWriter
from tutor.pyq.splitter import split_paper
from tutor.repositories.sqlite import SQLiteCacheRepository, SQLiteDatabase, SQLitePYQRepository

ROOT = Path(__file__).resolve().parents[1]
TCS_PAPER = (ROOT / "samples" / "pyq" / "TCS-514_end_sem_2023.txt").read_text(encoding="utf-8")
KCS_PAPER = (ROOT / "samples" / "pyq" / "KCS-401_os_2022.txt").read_text(encoding="utf-8")
USER = "user_12345"
COLLEGE = ["yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics", "sample"]
SCOPED = SubjectRef(USER, "TCS 514", "course=b.tech cse sem 5")
OUT_OF_SCOPE = ("TCP", "BCNF")
KEYWORDS = {
    "context switch": "Process concept",
    "control block": "Process concept",
    "thrashing": "Virtual memory",
    "threads": "Threads",
    "system call": "Operating system concepts",
    "critical section": "Critical section problem",
    "banker": "Deadlocks",
    "readers-writers": "Classical problems",
    "round robin": "Scheduling algorithms",
    "SCAN": "Disk scheduling",
    "paging": "Paging",
    "page replacement": "Virtual memory",
}


class SyllabusAwareLLM(LLMProvider):
    """Plays the strong model: reads the numbered candidates and picks the one a keyword points to."""

    def __init__(self, solution: str = "A model answer about operating systems and processes.") -> None:
        self.calls: list[tuple[str, str]] = []
        self.solution = solution

    async def complete(self, model_id, messages, *, temperature=0.2, json_mode=False):
        prompt = messages[-1].content
        self.calls.append((model_id, prompt))
        if "Syllabus topics:" in prompt and "<question>" in prompt:
            return json.dumps(self._map(prompt))
        if "<source>" in prompt:  # claim extraction for solutions
            return json.dumps({"claims": ["A model answer about operating systems and processes."]})
        return self.solution

    def _map(self, prompt):
        question = prompt.split("<question>")[1].split("</question>")[0]
        if any(word in question for word in OUT_OF_SCOPE):
            return {"in_syllabus": False, "topic": None, "reason": "not an operating systems topic"}
        listing = re.findall(r"^(\d+)\. (.+)$", prompt.split("Question:")[0], re.MULTILINE)
        for keyword, topic in KEYWORDS.items():
            if keyword.lower() in question.lower():
                for number, line in listing:
                    if f"> {topic}:" in line:
                        return {"in_syllabus": True, "topic": int(number), "reason": f"about {topic}"}
        return {"in_syllabus": True, "topic": 1, "reason": "closest topic"}

    def stream(self, model_id, messages, *, temperature=0.2):
        async def gen():
            yield "ok"

        return gen()

    async def embed(self, model_id, texts):
        from fakes import bag_of_words

        return [bag_of_words(t) for t in texts]


class FakeOcr(OcrEngine):
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def read(self, image: bytes) -> str:
        self.calls += 1
        return self.text


# ---------------------------------------------------------------- splitter


def test_splitter_reads_metadata_marks_parts_and_sections():
    meta, questions = split_paper(TCS_PAPER)
    assert (meta.source_code, meta.exam, meta.year) == ("TCS 514", "End Semester", 2023)
    numbers = [q.number for q in questions]
    assert numbers == ["1", "2", "3", "4", "5(a)", "5(b)", "5(c)", "6", "7", "8"]
    marks = {q.number: q.marks for q in questions}
    assert marks["1"] == 2 and marks["5(b)"] == 5 and marks["6"] == 10  # section, bracket and '(10 marks)'
    assert questions[3].text == "What is thrashing?"  # 'SECTION B' heading is not glued on
    assert questions[4].text.startswith("Explain the critical section")  # 'Attempt any two parts' dropped
    assert "[5]" not in questions[5].text


def test_splitter_handles_other_layouts_and_gate_options():
    meta, questions = split_paper(KCS_PAPER)
    assert meta.source_code == "KCS 401" and [q.marks for q in questions] == [2, 2, 2, 7, 7, 7, 7]
    assert questions[1].text == "Define thrashing."
    gate = (
        "GATE 2024 Computer Science and Information Technology\nQ.1 - Q.5 Carry ONE mark each.\n"
        "Q.1 Which statement is correct?\n(A) one\n(B) two\n(C) three\n(D) four\n"
        "Q.26 - Q.55 Carry TWO marks each.\nQ.26 How many page faults occur under FIFO with 3 frames?\n"
    )
    meta, questions = split_paper(gate)
    assert meta.exam == "GATE" and meta.year == 2024 and meta.source_code == ""  # 'GATE 2024' is not a code
    assert [(q.number, q.marks) for q in questions] == [("1", 1), ("26", 2)]
    assert "(A) one" in questions[0].text and "(D) four" in questions[0].text  # options stay in the question


def test_splitter_finds_nothing_in_prose():
    assert split_paper("This is a syllabus about operating systems.\nIt has no questions.")[1] == []


# ---------------------------------------------------------------- OCR plumbing


def test_ocr_boxes_are_rebuilt_into_reading_order_lines():
    def box(x, y):
        return [[x, y], [x + 50, y], [x + 50, y + 20], [x, y + 20]]

    result = [
        [box(200, 101), "switch?", 0.9],
        [box(0, 50), "Paper Code: KCS-401", 0.95],
        [box(0, 100), "1. What is a context", 0.9],
        [box(0, 150), "smudge", 0.2],  # low confidence: dropped
    ]
    assert boxes_to_text(result) == "Paper Code: KCS-401\n1. What is a context switch?"


def test_images_and_scanned_pdfs_go_through_ocr_only_when_available():
    ocr = FakeOcr("1. What is a context switch?")
    assert extract("paper.jpg", b"jpeg-bytes", ocr).pages == ["1. What is a context switch?"]
    assert extract("paper.jpg", b"x", ocr).used_ocr
    with pytest.raises(ExtractionError, match="OCR"):
        extract("paper.png", b"x", None)
    scanned = _scanned_pdf()
    assert extract("scan.pdf", scanned, ocr).used_ocr and ocr.calls == 3
    with pytest.raises(ExtractionError, match="no text layer"):
        extract("scan.pdf", scanned, None)


def _scanned_pdf() -> bytes:
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", (60, 20), "white").save(image, "PNG")
    out = io.BytesIO()
    pdf = canvas.Canvas(out)
    pdf.drawImage(ImageReader(io.BytesIO(image.getvalue())), 10, 10, 60, 20)
    pdf.save()
    return out.getvalue()


# ---------------------------------------------------------------- de-duplication


def test_near_identical_questions_group_across_papers_but_different_ones_do_not():
    items = [
        (1, "What is a context switch?"),
        (2, "Explain the banker's algorithm for deadlock avoidance with an example."),
        (3, "Explain the banker's algorithm for deadlock avoidance with a suitable example."),
        (4, "Explain context switch."),
        (5, "Explain the SCAN and C-SCAN disk scheduling algorithms."),
        (6, "What is thrashing?"),
    ]
    groups = group_duplicates(items)
    assert groups[3] == groups[2] == 2 and groups[4] == groups[1] == 1
    assert len({groups[5], groups[6], groups[1], groups[2]}) == 4


# ---------------------------------------------------------------- mapper


def _concepts():
    return [
        Concept("u1/a", "Unit I", "Process concept", "context switch"),
        Concept("u1/b", "Unit I", "Process concept", "process control block"),
        Concept("u3/a", "Unit III", "Deadlocks", "banker's algorithm"),
        Concept("u4/a", "Unit IV", "Paging", "TLB"),
    ]


async def test_mapper_decides_scope_and_validates_the_pick(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    from tutor.core.concept_matcher import SemanticMatcher

    llm = SyllabusAwareLLM()
    cache = SQLiteCacheRepository(SQLiteDatabase(settings.sqlite_path))
    mapper = PYQMapper(llm, router, SemanticMatcher(llm, router, cache))
    decision = await mapper.map("u", "How does a TLB speed up paging?", _concepts())
    assert decision.in_scope and decision.concept.concept_id == "u4/a"
    model, prompt = llm.calls[-1]
    assert model == router.model_for(__import__("tutor.llm.router", fromlist=["Job"]).Job.PYQ_MAPPING)
    assert "<question>How does a TLB speed up paging?</question>" in prompt
    out = await mapper.map("u", "Explain the TCP three-way handshake.", _concepts())
    assert not out.in_scope and out.concept is None and out.reason

    class Broken(SyllabusAwareLLM):
        async def complete(self, model_id, messages, *, temperature=0.2, json_mode=False):
            return json.dumps({"in_syllabus": True, "topic": 99})

    broken = PYQMapper(Broken(), router, SemanticMatcher(Broken(), router, cache))
    with pytest.raises(MappingUnavailableError):
        await broken.map("u", "What is a context switch?", _concepts())


# ---------------------------------------------------------------- mark bands and solutions


def test_mark_bands_pick_structure_by_marks(settings, tmp_path):
    bands = MarkBands.from_yaml(settings.mark_bands_file)
    assert [bands.for_marks(m).name for m in (1, 2, 5, 7, 10, 150)] == [
        "short",
        "short",
        "structured",
        "structured",
        "long",
        "long",
    ]
    assert bands.label == "AI-generated, verify before relying on it."
    assert "150-200" in bands.for_marks(5).words and "Diagram" in bands.for_marks(10).structure
    bad = tmp_path / "bands.yaml"
    bad.write_text("bands: []\nlabel: x\n", encoding="utf-8")
    with pytest.raises(MarkBandError):
        MarkBands.from_yaml(bad)


async def test_solution_prompt_carries_the_band(settings):
    router = ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")
    llm = SyllabusAwareLLM()
    writer = SolutionWriter(llm, router, MarkBands.from_yaml(settings.mark_bands_file))
    await writer.write("Explain paging.", 10, "Paging")
    prompt = llm.calls[-1][1]
    assert (
        "Marks: 10 (long answer)" in prompt and "350-450" in prompt and "<question>Explain paging.</question>" in prompt
    )


# ---------------------------------------------------------------- end to end through the tutor


async def _ready(settings, llm=None, ocr=None):
    jobs = RecordingJobRunner()
    tutor = build_tutor(settings, llm=llm or SyllabusAwareLLM(), jobs=jobs, ocr=ocr or FakeOcr(""))
    for text in ["", *COLLEGE]:
        [p async for p in tutor.handle(InboundMessage(USER, text))]
    jobs.jobs.clear()
    return tutor, jobs


async def say(tutor, text):
    return [p async for p in tutor.handle(InboundMessage(USER, text))]


async def upload(tutor, name, text):
    return [p async for p in tutor.upload(USER, name, text.encode("utf-8"))]


def ids(reply_text):
    return [int(n) for n in re.findall(r"^#(\d+) ", reply_text, re.MULTILINE)]


async def test_upload_review_map_dedup_and_pdfs(settings):
    llm = SyllabusAwareLLM()
    tutor, jobs = await _ready(settings, llm)
    review = (await upload(tutor, "TCS-514_end_sem_2023.txt", TCS_PAPER))[-1]
    assert "10 questions found" in review.text and "TCS 514" in review.text
    assert review.buttons == ["Map these questions"]
    first, *_ = ids(review.text)
    assert (await say(tutor, f"marks {first}: 3"))[-1].text == f"#{first} is now 3 marks."
    assert "Deleted" in (await say(tutor, f"delete {first + 2}"))[-1].text  # drop 'threads' question
    assert "Updated" in (await say(tutor, f"edit {first + 1}: What is a context switch in an OS?"))[-1].text

    await say(tutor, "Map these questions")
    assert [name for name, _ in jobs.jobs] == ["pyq-map:TCS 514"]
    await jobs.run_all()
    mapped_calls = sum("<question>" in p for _, p in llm.calls)
    assert mapped_calls == 9  # one call per distinct question (9 left after the delete)

    await upload(tutor, "KCS-401_os_2022.txt", KCS_PAPER)
    await say(tutor, "map questions")
    await jobs.run_all()
    # 'banker' (TCS Q5(b)) and 'thrashing' (TCS Q4) repeat: they inherit the mapping, no new model call
    assert sum("<question>" in p for _, p in llm.calls) == mapped_calls + 5  # banker and thrashing reuse

    status = (await say(tutor, "pyq"))[-1].text
    assert "2 paper(s), 16 questions: 14 in the TCS 514 syllabus, 2 not in it, 0 not mapped" in status
    out = (await say(tutor, "not in syllabus"))[-1].text
    assert "BCNF" in out and "TCP" in out and "include <number>" in out

    view = tutor.subject_view(USER)["pyq"]
    assert view["in_scope"] == 14 and view["mapping"]["status"] == "done"
    pyq_pdf = _pdf_text(tutor.export(USER, ExportKind.PYQ).data)
    assert "banker" in pyq_pdf and "asked 2 times" in pyq_pdf and "KCS 401" in pyq_pdf and "TCS 514" in pyq_pdf
    assert "BCNF" not in pyq_pdf and "TCP" not in pyq_pdf  # the not-in-syllabus list is never printed
    assert "Deadlocks" in pyq_pdf

    plan = (await say(tutor, "plan"))[-1].text
    assert "mapped PYQs" in plan


async def test_solutions_are_marks_aware_need_marks_and_queue_claims(settings):
    llm = SyllabusAwareLLM()
    tutor, jobs = await _ready(settings, llm)
    review = (await upload(tutor, "p.txt", "Subject Code: TCS 514\nQ1. What is thrashing? [2]\nQ2. Explain paging."))[
        -1
    ]
    _, second = ids(review.text)
    await say(tutor, "Map these questions")
    await jobs.run_all()
    reply = (await say(tutor, "solutions"))[-1].text
    assert "Writing 1 marks-aware solution" in reply and f"#{second}" in reply and "marks" in reply
    await jobs.run_all()  # writes the solution and queues its claims
    await jobs.run_all()  # claim extraction
    prompts = [p for _, p in llm.calls if "Marks:" in p]
    assert len(prompts) == 1 and "Marks: 2 (short answer)" in prompts[0]
    solutions = _pdf_text(tutor.export(USER, ExportKind.SOLUTIONS).data)
    assert "AI-generated, verify before relying on it" in solutions and "[marks needed]" in solutions
    notes = _pdf_text(tutor.export(USER, ExportKind.NOTES).data)
    assert "A model answer" not in notes.split("Claims to verify")[0]  # solutions are not notes
    from tutor.repositories.sqlite import SQLiteClaimRepository

    assert SQLiteClaimRepository(SQLiteDatabase(settings.sqlite_path)).for_subject(SCOPED)


async def test_ocr_upload_is_flagged_for_review(settings):
    ocr = FakeOcr("Paper Code: KCS-401\n1. What is a context switch?\n2. Define thrashing.")
    tutor, _ = await _ready(settings, ocr=ocr)
    reply = [p async for p in tutor.upload(USER, "photo.jpg", b"jpeg")][-1]
    assert "read with OCR" in reply.text and "2 questions found" in reply.text and ocr.calls == 1
    bad = [p async for p in tutor.upload(USER, "notes.txt", b"Just some notes without numbering")][-1]
    assert "couldn't find numbered questions" in bad.text


async def test_pyq_data_is_isolated_per_subject_and_user(settings):
    tutor, jobs = await _ready(settings)
    await upload(tutor, "p.txt", TCS_PAPER)
    await say(tutor, "Map these questions")
    await jobs.run_all()
    repo = SQLitePYQRepository(SQLiteDatabase(settings.sqlite_path))
    assert len(repo.questions(SCOPED)) == 10
    assert repo.questions(SubjectRef("someone_else", "TCS 514", SCOPED.scope)) == []
    assert repo.questions(SubjectRef(USER, "TCS 515", SCOPED.scope)) == []
    await say(tutor, "switch to TCS 515")
    assert "No question papers yet for TCS 515" in (await say(tutor, "pyq"))[-1].text
    from tutor.repositories.sqlite import SQLiteProfileRepository

    SQLiteProfileRepository(SQLiteDatabase(settings.sqlite_path)).delete_user(USER)
    assert repo.questions(SCOPED) == [] and repo.papers(SCOPED) == []


async def test_mapping_failure_leaves_questions_pending_for_retry(settings):
    class Down(SyllabusAwareLLM):
        async def complete(self, model_id, messages, *, temperature=0.2, json_mode=False):
            if "<question>" in messages[-1].content:
                from tutor.llm.base import LLMError

                raise LLMError("ollama down")
            return await super().complete(model_id, messages, temperature=temperature, json_mode=json_mode)

    tutor, jobs = await _ready(settings, Down())
    await upload(tutor, "p.txt", KCS_PAPER)
    await say(tutor, "Map these questions")
    await jobs.run_all()
    status = tutor.subject_view(USER)["pyq"]
    assert status["mapping"]["status"] == "failed" and status["pending"] == 7
    assert isinstance((await say(tutor, "map questions"))[-1], OutboundReply) and jobs.jobs  # retry queued


def test_plan_weightage_blends_pyq_frequency():
    from tutor.core.plan_service import _blend

    assert _blend(0.2, 0, 0) == 0.2  # no PYQs: syllabus weight only
    assert _blend(0.2, 3, 10) == pytest.approx(0.5 * 0.2 + 0.5 * 0.3)


def _pdf_text(data: bytes) -> str:
    return " ".join((page.extract_text() or "") for page in PdfReader(io.BytesIO(data)).pages)


def test_real_app_factory_wires_everything(settings, monkeypatch):
    # regression: create_app() wires separately from build_tutor(); a missed argument only failed at startup
    import tutor.app

    monkeypatch.setattr(tutor.app, "get_settings", lambda: settings)
    app = tutor.app.create_app()  # constructs only: no model, OCR or network call happens here
    assert any(getattr(r, "path", "") == "/api/export/{kind}" for r in app.routes)
