import json
from pathlib import Path

import pytest

from fakes import ScriptedLLM
from tutor.analysis.deep_analysis import DeepAnalyzer
from tutor.curriculum.exam_config import ExamCatalog
from tutor.curriculum.implementations import CollegeSubjectCurriculum, ExamCurriculum
from tutor.domain.models import Concept, ConceptOrigin, Subject, SubjectKind, SubjectRef, TopicOrigin
from tutor.ingestion.syllabus_model import to_concepts
from tutor.ingestion.syllabus_parser import parse_syllabus
from tutor.ingestion.text_extract import ExtractionError, extract_text
from tutor.ingestion.topic_extractor import LLMTopicExtractor
from tutor.llm.router import ModelRouter
from tutor.repositories.sqlite import (
    SQLiteArtifactRepository,
    SQLiteConceptRepository,
    SQLiteDatabase,
    SQLiteSubjectRepository,
)
from tutor.storage.base import LocalBlobStorage, StorageAccessError, safe_filename

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = (ROOT / "samples" / "syllabus" / "TCS-514_operating_systems.txt").read_text(encoding="utf-8")


@pytest.fixture
def router(settings):
    return ModelRouter.from_yaml(settings.model_router_file, "ollama", "small")


def test_parser_reads_units_weights_subtopics_and_references():
    parsed = parse_syllabus(SAMPLE)
    assert [u.title for u in parsed.units][:2] == ["Introduction and Processes", "CPU Scheduling"]
    assert [u.weight_hint for u in parsed.units] == [8, 8, 10, 8, 6]
    deadlocks = next(t for t in parsed.units[2].topics if t.title == "Deadlocks")
    assert "resource allocation graph" in deadlocks.subtopics
    assert any("Silberschatz" in r for r in parsed.references)
    assert all("CO1" not in t.title for u in parsed.units for t in u.topics)  # course outcomes ignored


def test_concepts_have_unique_ids_and_weights_sum_to_one():
    concepts = to_concepts(parse_syllabus(SAMPLE))
    assert len({c.concept_id for c in concepts}) == len(concepts)
    assert abs(sum(c.weightage for c in concepts) - 1) < 1e-4  # per-concept weights are rounded
    # FCFS appears in two units; ids must still differ
    assert len([c for c in concepts if c.subtopic == "FCFS"]) == 2


def test_parser_variants():
    text = "Module 1 - Basics [6 lectures]\n- Sets, relations\nModule 2: Graphs\nTrees; Paths\nReferences\nBook A"
    parsed = parse_syllabus(text)
    assert [u.title for u in parsed.units] == ["Basics", "Graphs"]
    assert [t.title for t in parsed.units[1].topics] == ["Trees", "Paths"]
    assert parsed.references == ["Book A"]


def test_gate_config_loads_and_matches_aliases():
    catalog = ExamCatalog.from_dir(ROOT / "config" / "exams")
    config = catalog.find("gate cs")
    assert config is not None and config.code == "GATE CSE"
    assert config.pattern.negative_marking
    assert len(to_concepts(config.syllabus)) > 50
    assert catalog.find("CAT") is None


def test_curricula_expose_combined_scope_with_provenance(tmp_path):
    db = SQLiteDatabase(tmp_path / "c.db")
    ref = SubjectRef("u", "TCS 514")
    SQLiteSubjectRepository(db).ensure(Subject(ref, SubjectKind.COLLEGE))
    repo = SQLiteConceptRepository(db)
    repo.upsert_many(ref, to_concepts(parse_syllabus(SAMPLE)))
    repo.upsert_many(ref, [Concept("x/rtos", "Extra", "Real-time OS", origin=ConceptOrigin.TAUGHT_IN_CLASS)])
    repo.upsert_many(ref, [Concept("extra/rust", "Learner requests", "Rust", origin=ConceptOrigin.LEARNER_REQUEST)])
    topics = CollegeSubjectCurriculum(ref, repo).scope_topics()
    assert CollegeSubjectCurriculum(ref, repo).curriculum_id == "TCS 514"
    assert any(t.title == "Real-time OS" and t.origin is TopicOrigin.TAUGHT_IN_CLASS for t in topics)
    assert not any(t.title == "Rust" for t in topics)  # learner requests are outside scope
    config = ExamCatalog.from_dir(ROOT / "config" / "exams").find("GATE CSE")
    assert ExamCurriculum(ref, config, repo).marking_pattern().mark_bands == (1, 2)


def test_text_extraction_rejects_unsupported_and_images():
    assert extract_text("s.txt", b"Unit 1: A") == ["Unit 1: A"]
    with pytest.raises(ExtractionError):
        extract_text("s.exe", b"x")
    with pytest.raises(ExtractionError):
        extract_text("s.png", b"x")
    with pytest.raises(ExtractionError):
        extract_text("s.pdf", b"not a pdf")


def test_storage_is_per_user_and_path_safe(tmp_path):
    storage = LocalBlobStorage(tmp_path)
    key = storage.put("alice", "a/b.txt", b"hi")
    assert storage.get("alice", key) == b"hi"
    with pytest.raises(StorageAccessError):
        storage.get("bob", key)
    with pytest.raises(StorageAccessError):
        storage.get("alice", key.split("/")[0] + "/../../escape.txt")
    assert safe_filename("..\\..\\evil name?.pdf") == "evil_name_.pdf"
    storage.delete_user("alice")
    assert not any(tmp_path.iterdir())


async def test_llm_extractor_keeps_only_topics_present_in_text(router):
    text = "Course on graphs. Topics: Trees, Shortest paths."
    reply = {"units": [{"title": "U1", "topics": [{"title": "Trees"}, {"title": "Quantum gravity"}]}]}
    parsed = await LLMTopicExtractor(ScriptedLLM([json.dumps(reply)]), router).extract(text)
    assert [t.title for t in parsed.units[0].topics] == ["Trees"]


async def test_deep_analysis_validates_and_persists(tmp_path, router):
    db = SQLiteDatabase(tmp_path / "a.db")
    ref = SubjectRef("u", "TCS 514")
    SQLiteSubjectRepository(db).ensure(Subject(ref, SubjectKind.COLLEGE))
    concepts, artifacts = SQLiteConceptRepository(db), SQLiteArtifactRepository(db)
    concepts.upsert_many(ref, to_concepts(parse_syllabus("Unit 1: A\nStacks, Queues\nUnit 2: B\nRecursion")))
    unit1 = {
        "topics": [
            {"title": "Stacks", "depth": "basic", "minutes": 30},
            {"title": "Queues", "depth": "weird", "minutes": 999, "prerequisites": ["Stacks", "Made up"]},
        ]
    }
    llm = ScriptedLLM([json.dumps(unit1), "garbage, not json"])  # unit 2 fails -> defaults
    status = await DeepAnalyzer(llm, router, concepts, artifacts).run(ref)
    assert status["status"] == "done"
    by_topic = {c.topic: c for c in concepts.list(ref)}
    assert by_topic["Queues"].depth == "intermediate" and by_topic["Queues"].est_minutes == 180
    assert by_topic["Queues"].prerequisites == ("a/stacks",)
    assert by_topic["Recursion"].depth == "intermediate"  # defaults after a failed unit
    assert artifacts.get(ref, "analysis")["status"] == "done"
