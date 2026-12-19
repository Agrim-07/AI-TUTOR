"""Claims to verify: factual statements made by the Writer, queued for the Verifier.

Runs as a background job after each chunk, so it adds no latency to the reply. Claims are stored
as UNVERIFIED with the source model, then (if enabled) cross-checked by the Verifier in the same job.
The notes PDF shows each claim's status.
"""

from __future__ import annotations

import logging

from tutor.domain.models import Claim, SubjectRef
from tutor.llm.base import ChatMessage, LLMError, LLMProvider, Role
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import Job, ModelRouter
from tutor.repositories.base import ClaimRepository
from tutor.teaching import prompts
from tutor.teaching.verifier import ClaimVerifier

logger = logging.getLogger(__name__)

MAX_CLAIMS = 8
MIN_CLAIM_CHARS = 12
MAX_CLAIM_CHARS = 300


class ClaimExtractor:
    """Uses the fast model to list checkable claims; keeps only text that is grounded in the chunk's words."""

    def __init__(
        self, llm: LLMProvider, router: ModelRouter, claims: ClaimRepository, verifier: ClaimVerifier | None = None
    ) -> None:
        self._llm = llm
        self._router = router
        self._claims = claims
        self._verifier = verifier  # None: claims stay queued as unverified (VERIFY_CLAIMS=false)

    async def extract(self, chunk: str) -> list[str]:
        """Return claim sentences found in the chunk."""
        reply = await self._llm.complete(
            self._router.model_for(Job.ROUTING),
            [ChatMessage(Role.SYSTEM, prompts.CLAIMS_SYSTEM), ChatMessage(Role.USER, f"<source>{chunk}</source>")],
            temperature=0.0,
            json_mode=True,
        )
        raw = extract_json_object(reply).get("claims", [])
        chunk_words = set(_words(chunk))
        kept: list[str] = []
        for item in raw if isinstance(raw, list) else []:
            text = " ".join(str(item).split())
            words = _words(text)
            if not (MIN_CLAIM_CHARS <= len(text) <= MAX_CLAIM_CHARS) or not words:
                continue
            if sum(w in chunk_words for w in words) / len(words) < 0.6:  # invented, not from the chunk
                continue
            if text not in kept:
                kept.append(text)
        return kept[:MAX_CLAIMS]

    async def record(self, ref: SubjectRef, concept_id: str, lesson_id: int, chunk: str, source_model: str) -> int:
        """Extract and store claims; failures are logged, never raised (background job)."""
        try:
            texts = await self.extract(chunk)
        except (LLMError, ModelOutputError):
            logger.warning("claim extraction failed for lesson %s", lesson_id)
            return 0
        self._claims.add_many([Claim(ref, concept_id, lesson_id, t, source_model) for t in texts])
        if self._verifier is not None and texts:
            report = await self._verifier.verify(ref, lesson_id=lesson_id)
            logger.info("claims of lesson %s checked: %s", lesson_id, report)
        return len(texts)


def _words(text: str) -> list[str]:
    return [w.strip(".,;:()'\"!?").lower() for w in text.split() if len(w.strip(".,;:()'\"!?")) > 2]
