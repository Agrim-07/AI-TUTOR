"""Stage 5: notes and Q&A PDFs - content, provenance labels, subject isolation, safe rendering."""

import io
import json

from fastapi.testclient import TestClient
from pypdf import PdfReader

from fakes import RecordingJobRunner, ScriptedLLM
from tutor.app import build_tutor
from tutor.channels.base import InboundMessage
from tutor.channels.web.server import create_web_app
from tutor.core.export_service import ExportKind
from tutor.rendering.base import DocSection
from tutor.rendering.pdf import ReportLabRenderer

CHUNK = "An operating system manages hardware and gives programs services through system calls."
IDEA = "programs ask the operating system for services"
Q1 = {"question": "Why do programs use system calls?", "required_ideas": [IDEA], "misconceptions": []}
BAD = {
    "ideas": [{"idea": IDEA, "present": False}],
    "misconception": "thinks programs talk to hardware directly",
    "misconception_evidence": "programs talk to the disk directly",
}
CLAIMS = {"claims": ["An operating system manages hardware."]}
CHECKS = {"checks": [{"n": 1, "verdict": "agree", "note": ""}]}  # the Verifier's cross-check
USER = "user_12345"
COLLEGE = ["yes", "1", "B.Tech CSE sem 5", "TCS 514", "in 20 days", "8+ CGPA", "90", "some basics", "sample"]


def dev(user):
    return {"X-Tutor-Device": user}


def pdf_text(data: bytes) -> str:
    return " ".join(" ".join((page.extract_text() or "").split()) for page in PdfReader(io.BytesIO(data)).pages)


async def say(tutor, text):
    return [p async for p in tutor.handle(InboundMessage(USER, text))]


async def studied_tutor(settings):
    jobs = RecordingJobRunner()
    llm = ScriptedLLM([json.dumps(c) for c in (Q1, CLAIMS, CHECKS, BAD)], stream_text=CHUNK)
    tutor = build_tutor(settings, llm=llm, jobs=jobs)
    for text in ["", *COLLEGE]:
        await say(tutor, text)
    jobs.jobs.clear()
    await say(tutor, "next")
    await jobs.run_all()  # claims
    await say(tutor, "programs <b>talk</b> to the disk & <img src=x> directly")
    return tutor


async def test_notes_pdf_has_lessons_provenance_and_claims(settings):
    tutor = await studied_tutor(settings)
    exported = tutor.export(USER, ExportKind.NOTES)
    assert exported.filename == "TCS-514_notes.pdf" and exported.data.startswith(b"%PDF")
    text = pdf_text(exported.data)
    assert "TCS 514: study notes" in text and "Introduction and Processes" in text
    assert "gives programs services through system calls" in text
    assert "model-only (unverified)" in text and "written by" in text
    assert "Claims to verify" in text and "[cross-checked] An operating system manages hardware." in text
    assert "it is not proof" in text  # the label is explained honestly
    assert "never used to train" in text


async def test_qa_pdf_shows_answer_verdict_ideas_and_escapes_markup(settings):
    tutor = await studied_tutor(settings)
    text = pdf_text(tutor.export(USER, ExportKind.QA).data)
    assert "Q1. Why do programs use system calls?" in text
    assert "<b>talk</b> to the disk & <img src=x> directly" in text  # shown literally, not as markup
    assert "Verdict: misunderstood" in text and "thinks programs talk to hardware directly" in text
    assert IDEA in text


async def test_exports_contain_only_the_active_subject(settings):
    tutor = await studied_tutor(settings)
    await say(tutor, "switch to GATE CSE")
    gate_notes = pdf_text(tutor.export(USER, ExportKind.NOTES).data)
    gate_qa = pdf_text(tutor.export(USER, ExportKind.QA).data)
    assert "GATE CSE" in gate_notes and "system calls" not in gate_notes and "Nothing here yet" in gate_notes
    assert "system calls" not in gate_qa


def test_renderer_handles_bullets_bold_and_unicode(tmp_path):
    sections = [DocSection("Unit 1", "Intro **bold** text\n- first point\n- second — point ✓ नमस्ते")]
    out = ReportLabRenderer().render("Title", sections, tmp_path / "x.pdf", disclaimer="Note")
    text = pdf_text(out.read_bytes())
    assert "bold" in text and "first point" in text and "**" not in text


async def test_web_download_endpoint(settings):
    tutor = await studied_tutor(settings)
    client = TestClient(create_web_app(tutor, max_message_chars=100))
    response = client.get("/api/export/notes", headers=dev(USER))
    assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
    assert 'filename="TCS-514_notes.pdf"' in response.headers["content-disposition"]
    assert client.get("/api/export/notes", headers=dev("new_user_9")).status_code == 404
    assert client.get("/api/export/secrets", headers=dev(USER)).status_code == 422
    assert client.get("/api/export/qa", headers=dev("../etc")).status_code == 422
