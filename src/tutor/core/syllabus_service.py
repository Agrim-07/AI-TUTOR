"""Syllabus ingestion use case: upload -> text -> structure -> concepts -> background deep analysis."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from tutor.analysis.deep_analysis import ANALYSIS_KIND, DeepAnalyzer
from tutor.core.jobs import JobRunner
from tutor.domain.models import ConceptOrigin, SubjectRef
from tutor.ingestion.syllabus_model import ParsedSyllabus, to_concepts
from tutor.ingestion.syllabus_parser import parse_syllabus
from tutor.ingestion.text_extract import SUPPORTED_SUFFIXES, ExtractionError, extract_text
from tutor.ingestion.topic_extractor import LLMTopicExtractor
from tutor.llm.base import LLMError
from tutor.llm.json_utils import ModelOutputError
from tutor.repositories.base import ArtifactRepository, ConceptRepository, DocumentRepository
from tutor.storage.base import BlobStorage, safe_filename

logger = logging.getLogger(__name__)

SYLLABUS_KIND = "syllabus"


@dataclass(frozen=True)
class IngestResult:
    """Summary shown to the user after an upload."""

    units: list[str]
    concept_count: int
    references: list[str] = field(default_factory=list)
    used_llm: bool = False


class SyllabusService:
    """Owns syllabus ingestion for one subject at a time (SRP; channels only pass bytes in)."""

    def __init__(
        self,
        concepts: ConceptRepository,
        documents: DocumentRepository,
        artifacts: ArtifactRepository,
        storage: BlobStorage,
        extractor: LLMTopicExtractor,
        analyzer: DeepAnalyzer,
        jobs: JobRunner,
        max_upload_bytes: int,
    ) -> None:
        self._concepts = concepts
        self._documents = documents
        self._artifacts = artifacts
        self._storage = storage
        self._extractor = extractor
        self._analyzer = analyzer
        self._jobs = jobs
        self._max_bytes = max_upload_bytes

    async def ingest_upload(self, ref: SubjectRef, filename: str, data: bytes) -> IngestResult:
        """Validate, store, parse and register a syllabus file, then start deep analysis."""
        name = safe_filename(filename)
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ExtractionError("Please upload a PDF, TXT or MD syllabus.")
        if len(data) > self._max_bytes:
            raise ExtractionError(f"File too large (max {self._max_bytes // (1024 * 1024)} MB).")
        text = "\n".join(extract_text(name, data))
        digest = hashlib.sha256(data).hexdigest()
        key = self._storage.put(ref.user_id, f"{_subject_folder(ref)}/syllabus/{digest[:12]}-{name}", data)
        self._documents.add(ref, SYLLABUS_KIND, name, key, digest)
        parsed, used_llm = await self._structure(text)
        return await self.ingest_parsed(ref, parsed, used_llm=used_llm)

    async def ingest_parsed(self, ref: SubjectRef, parsed: ParsedSyllabus, *, used_llm: bool = False) -> IngestResult:
        """Register already-structured scope (exam config or parsed upload) and start deep analysis."""
        concepts = to_concepts(parsed, ConceptOrigin.OFFICIAL)
        self._concepts.upsert_many(ref, concepts)
        self._artifacts.save(
            ref,
            SYLLABUS_KIND,
            {"title": parsed.title, "references": parsed.references, "units": [u.title for u in parsed.units]},
        )
        self._artifacts.save(ref, ANALYSIS_KIND, {"status": "queued"})
        await self._jobs.submit(f"analysis:{ref.subject_code}", lambda: self._analyzer.run(ref))
        return IngestResult([u.title for u in parsed.units], len(concepts), parsed.references, used_llm)

    def analysis_status(self, ref: SubjectRef) -> str:
        """'none', 'queued', 'running', 'done' or 'failed'."""
        artifact = self._artifacts.get(ref, ANALYSIS_KIND)
        return artifact.get("status", "none") if artifact else "none"

    async def _structure(self, text: str) -> tuple[ParsedSyllabus, bool]:
        parsed = parse_syllabus(text)
        if parsed.topic_count():
            return parsed, False
        try:
            return await self._extractor.extract(text), True
        except (LLMError, ModelOutputError) as exc:
            raise ExtractionError("I couldn't find units or topics in that file. Is it a syllabus?") from exc


def _subject_folder(ref: SubjectRef) -> str:
    return hashlib.sha256(f"{ref.subject_code}|{ref.scope}".encode()).hexdigest()[:16]
