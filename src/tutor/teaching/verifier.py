"""Stage 8 (minimal): the Verifier cross-checks queued claims with a second, different model family.

What it is and is not:
- The verifier role (config/model_router.yaml) is a different model family from the writer on every
  tier, so it does not share the writer's blind spots. It judges each claim against general textbook
  knowledge: agree, disagree (with a one-line correction) or unsure.
- That is a CROSS-CHECK, not verification against a source, and the labels say so (ClaimStatus).
  Checking against cited open sources is the next step (roadmap: global verified correction registry).
- Claims are untrusted data in the prompt. Output that does not parse, or names a claim that was not
  asked about, is ignored; those claims stay "unverified" and are retried on the next run.
- It runs as a background job right after claim extraction, as one batched call per lesson, so it adds
  no latency to replies. scripts/verify_claims.py clears an older backlog.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from tutor.domain.models import Claim, ClaimStatus, SubjectRef
from tutor.llm.base import ChatMessage, LLMError, LLMProvider, Role
from tutor.llm.json_utils import ModelOutputError, extract_json_object
from tutor.llm.router import Job, ModelRouter
from tutor.repositories.base import ClaimRepository
from tutor.teaching import prompts

logger = logging.getLogger(__name__)

BATCH_SIZE = 8
MAX_NOTE_CHARS = 240
VERDICTS = {"agree": ClaimStatus.CROSS_CHECKED, "disagree": ClaimStatus.CONFLICTING, "unsure": ClaimStatus.UNSURE}


@dataclass(frozen=True)
class VerifyReport:
    """What one run did (counts by outcome)."""

    checked: int = 0
    cross_checked: int = 0
    conflicting: int = 0
    unsure: int = 0
    skipped: int = 0  # left unverified (failed call or unusable output)


class ClaimVerifier:
    """SRP: rules on queued claims; extraction stays in ClaimExtractor."""

    def __init__(self, llm: LLMProvider, router: ModelRouter, claims: ClaimRepository) -> None:
        self._llm = llm
        self._router = router
        self._claims = claims

    @property
    def model_id(self) -> str:
        """The checker model (recorded on every claim it rules on)."""
        return self._router.model_for(Job.VERIFICATION)

    async def verify(self, ref: SubjectRef, lesson_id: int | None = None, limit: int | None = None) -> VerifyReport:
        """Check unverified claims of one subject (optionally of one lesson); never raises (background job)."""
        pending = self._claims.for_subject(ref, ClaimStatus.UNVERIFIED)
        if lesson_id is not None:
            pending = [c for c in pending if c.lesson_id == lesson_id]
        pending = pending[:limit] if limit else pending
        totals = {"cross-checked": 0, "conflicting": 0, "unsure": 0, "skipped": 0}
        for start in range(0, len(pending), BATCH_SIZE):
            for outcome in await self._check_batch(ref, pending[start : start + BATCH_SIZE]):
                totals[outcome] += 1
        checked = len(pending) - totals["skipped"]
        return VerifyReport(
            checked, totals["cross-checked"], totals["conflicting"], totals["unsure"], totals["skipped"]
        )

    async def _check_batch(self, ref: SubjectRef, batch: list[Claim]) -> list[str]:
        numbered = "\n".join(f"{n}. {claim.text}" for n, claim in enumerate(batch, start=1))
        try:
            reply = await self._llm.complete(
                self.model_id,
                [
                    ChatMessage(Role.SYSTEM, prompts.VERIFIER_SYSTEM),
                    ChatMessage(Role.USER, f"Subject: {ref.subject_code}\n<source>\n{numbered}\n</source>"),
                ],
                temperature=0.0,
                json_mode=True,
            )
            checks = extract_json_object(reply).get("checks", [])
        except (LLMError, ModelOutputError):
            logger.warning("claim verification failed for a batch of %d", len(batch))
            return ["skipped"] * len(batch)
        rulings: dict[int, tuple[ClaimStatus, str]] = {}
        for item in checks if isinstance(checks, list) else []:
            if not isinstance(item, dict):
                continue
            number, verdict = item.get("n"), str(item.get("verdict", "")).strip().lower()
            if isinstance(number, int) and 1 <= number <= len(batch) and verdict in VERDICTS:
                note = " ".join(str(item.get("note") or "").split())[:MAX_NOTE_CHARS]
                rulings.setdefault(number, (VERDICTS[verdict], note))
        outcomes = []
        for number, claim in enumerate(batch, start=1):
            if number not in rulings or claim.claim_id is None:
                outcomes.append("skipped")
                continue
            status, note = rulings[number]
            self._claims.record_check(ref, claim.claim_id, status, self.model_id, note)
            outcomes.append(status.value)
        return outcomes
