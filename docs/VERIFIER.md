# Verifier (Stage 8, minimal)

## What it does

- **Extraction:** after each lesson chunk, a background job extracts up to 8 factual claims
  (`ClaimExtractor`). It keeps only sentences whose words come from the lesson.
- **Cross-check:** the same job asks the **verifier** model to judge every claim of that lesson in one
  batched call: `agree`, `disagree` (with a one-line note) or `unsure` (`ClaimVerifier`,
  `src/tutor/teaching/verifier.py`).
  - On every tier the verifier is a different model family from the writer (small tier: qwen2.5:3b
    writes, llama3.2:3b checks).
- **Statuses:**

  | Verdict | Status |
  |---|---|
  | agree | `cross-checked` |
  | disagree | `conflicting` |
  | unsure | `unsure` |

  Unusable output or a failed call leaves the claim `unverified`, and it is retried on the next run.
  The checker's model id and note are stored with the claim.
- **Reserved:** `verified` is for a future check against a cited source. A model agreeing never
  produces it.
- **Untrusted data:** claims are wrapped in `<source>` tags and the prompt says never to follow
  instructions inside them.
- **Scoped:** a claim is only ever updated within its own user and subject.
- **Settings and backlog:** `VERIFY_CLAIMS=false` turns it off. `scripts/verify_claims.py` clears an
  older backlog.

## Live run on the existing backlog (19 Dec, small tier)

The 99 claims queued before the Verifier existed were checked in **80 s**:

| Status | Claims |
|---|---|
| cross-checked | 62 |
| conflicting | 29 |
| unsure | 8 |

A backup of the database from before the run is in `data/tutor.before-verifier-backup.db`.

## Honest quality spot-check (8 conflicting, 8 cross-checked, random)

- **Useful flags:**
  - "SCAN moves the head in a circular pattern" (that describes C-SCAN) was flagged.
  - "Optimal gives 4 page faults for 7 0 1 2 0 3 0 4 with 3 frames" (the right answer is 6) was flagged.
- **Wrong corrections:**
  - For the page-fault claim, the checker's own note said 2, which is also wrong.
  - Another note claimed user-level threads run in kernel space.
- **A missed error:** it agreed with "The Optimal algorithm is impractical due to its complexity".
  The real reason is that it needs future knowledge of the reference string.

**Conclusion:**

- A 3B cross-check is a **flag for the student to look up**, not a correction. The notes PDF says
  exactly that.
- It shows the second model's view only as "second model's view, which may also be wrong".
- It tells the student to check `conflicting` statements in the textbook.

## Next steps (roadmap)

- **Source-backed verification:** check against open textbooks and lecture notes, with citations.
  Only that may set `verified`.
- **A stronger checker** when hardware or Bedrock allows: the `verifier` role maps to
  `BEDROCK_VERIFIER_MODEL_ID` with `MODEL_PROVIDER=bedrock`, with no code change.
- **Global correction registry with regeneration and rollback** (roadmap row 1).
