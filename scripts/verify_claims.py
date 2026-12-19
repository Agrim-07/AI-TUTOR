r"""Cross-check the backlog of unverified claims with the verifier model (LIVE: needs Ollama).

New lessons are checked automatically in the background (VERIFY_CLAIMS=true). This script clears
claims queued before that existed, subject by subject. It changes only claim statuses and notes.

Usage:  .venv\Scripts\python.exe scripts\verify_claims.py [--tier small] [--limit 20] [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections import Counter

from tutor.app import build_llm, build_router
from tutor.config.settings import ModelTier, get_settings
from tutor.domain.models import ClaimStatus, SubjectRef
from tutor.repositories.sqlite import SQLiteClaimRepository, SQLiteDatabase
from tutor.teaching.verifier import ClaimVerifier


def subjects_with_pending(db: SQLiteDatabase) -> list[SubjectRef]:
    """Every subject that still has unverified claims."""
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT user_id, subject_code, scope FROM claims WHERE status = ? ORDER BY 1, 2, 3",
            (ClaimStatus.UNVERIFIED.value,),
        ).fetchall()
    return [SubjectRef(user, code, scope) for user, code, scope in rows]


async def run(tier: str | None, limit: int | None, dry_run: bool) -> None:
    """Check pending claims and print a summary (claim text is never logged, only counts)."""
    settings = get_settings()
    if tier:
        settings = settings.model_copy(update={"model_tier": ModelTier(tier)})
    db = SQLiteDatabase(settings.sqlite_path)
    repo = SQLiteClaimRepository(db)
    refs = subjects_with_pending(db)
    pending = sum(len(repo.for_subject(ref, ClaimStatus.UNVERIFIED)) for ref in refs)
    verifier = ClaimVerifier(build_llm(settings), build_router(settings), repo)
    print(f"{pending} unverified claims in {len(refs)} subject(s); checker: {verifier.model_id}")
    if dry_run:
        return
    started, left = time.perf_counter(), limit
    for ref in refs:
        if left is not None and left <= 0:
            break
        report = await verifier.verify(ref, limit=left)
        left = None if left is None else left - report.checked - report.skipped
        print(f"  {ref.subject_code}: {report}", flush=True)
    after = Counter(c.status.value for ref in refs for c in repo.for_subject(ref))
    print(f"Done in {time.perf_counter() - started:.0f}s. Status counts now: {dict(after)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-check unverified claims with the verifier model.")
    parser.add_argument("--tier", choices=[t.value for t in ModelTier])
    parser.add_argument("--limit", type=int, help="check at most this many claims")
    parser.add_argument("--dry-run", action="store_true", help="only count pending claims")
    args = parser.parse_args()
    asyncio.run(run(args.tier, args.limit, args.dry_run))
