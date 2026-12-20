# Status at the deadline (20 Dec, before 9 AM IST)

**Machine:** Windows 11, RTX 3050 (4 GB), Ollama 0.40.24.

**Tests:** 289 automated tests pass, with every model and network call mocked. Lint is clean.

## What works, honestly

**Columns:**

- **Designed:** the interface or approach exists.
- **Implemented:** the code is written.
- **Tested:** unit or integration tests with mocks.
- **Integrated:** wired into the running app.
- **WORKING:** seen working live on this laptop with real local models. ✗ means it was never run
  against the real external service.

| Feature | Designed | Implemented | Tested | Integrated | WORKING (live) |
|---|---|---|---|---|---|
| Profile onboarding (18+, college or exam, goal, time) | ✓ | ✓ | ✓ | ✓ | ✓ 19 Dec |
| Syllabus: sample, PDF and text upload; knowledge map | ✓ | ✓ | ✓ | ✓ | ✓ |
| Study plan | ✓ | ✓ | ✓ | ✓ | ✓ |
| Chunked teaching as **Strands Agents** (OllamaModel) | ✓ | ✓ | ✓ | ✓ | ✓ 19 Dec: 19–30 s per lesson on the small tier |
| Understanding checks, evidence-checked grading | ✓ | ✓ | ✓ | ✓ | ✓ about 26 s per grade; accuracy 15–16/25 |
| Item 1: non-answers during a check are not graded | ✓ | ✓ | ✓ (31 tests) | ✓ | ✓ 19 Dec ("what is a TLB?", "I like football", "teach me paging") |
| Item 2: paraphrase leniency, no invented misconceptions | ✓ | ✓ | ✓ | ✓ | ✓ measured: 14/25 → 15–16/25 |
| Gap re-teach, memory layers A–D, verify-on-"I understand" | ✓ | ✓ | ✓ | ✓ | ✓ (Stage 4 live) |
| PYQ mapper: OCR, splitting, scope mapping, solutions | ✓ | ✓ | ✓ | ✓ | ✓ (Stage 6 live) |
| PDFs: notes, Q&A, PYQs by topic, solutions | ✓ | ✓ | ✓ | ✓ | ✓ |
| Item 5a: Verifier cross-check of claims (Stage 8, minimal) | ✓ | ✓ | ✓ | ✓ | ✓ 99-claim backlog in 80 s; quality limits in `docs/VERIFIER.md` |
| Item 5b: rule guardrails (Stage 9, minimal) | ✓ | ✓ | ✓ (20 tests) | ✓ | tested through the real core; not demoed live |
| Item 4: `run.bat`, `stop.bat`, `run_tests.bat`, `--demo` | ✓ | ✓ | ✓ | ✓ | ✓ 19 Dec |
| Model router and tiers; `ModelSwapGate` for a 4 GB GPU | ✓ | ✓ | ✓ | ✓ | ✓ small and default tiers |
| Telegram bot (separate process) | ✓ | ✓ | ✓ (mock) | ✓ | partly: 20 Dec, lessons and uploads used live; the stale-reply fix is tested on Telegram with fakes only |
| Item 3: Bedrock through Strands `BedrockModel` (one setting) | ✓ | ✓ | ✓ (mock, no AWS) | ✓ | ✗ Bedrock access pending |
| Hosted OpenAI-compatible provider | ✓ | ✓ | ✓ (mock) | ✓ | ✗ no key added |
| AWS EC2 deploy kit | ✓ | ✓ | `bash -n`, archive check | n/a | ✗ not run on a real instance |
| MCP server (FastMCP) | ✓ | ✗ | ✗ | ✗ | ✗ → roadmap #21 |
| DynamoDB and S3 storage | ✓ (interfaces, settings) | ✗ | ✗ | ✗ | ✗ → roadmap #23 |
| Login (Google/Microsoft via Cognito) | ✓ (identity seam) | ✗ | ✗ | ✗ | ✗ → roadmap "Auth" |

**Live timings (19 Dec, `scripts/smoke_turn.py`):**

| Tier | First lesson | Grade |
|---|---|---|
| small | 30–86 s | about 27 s |
| default (7B writer) | 57 s | 103 s |

- The default-tier grade is slow because the 7B writer and the 3B assessor swap in the 4 GB GPU.
- The first lesson varies because deep analysis of the syllabus runs in the background at the
  same time.
- In the UI on a fresh demo database: lesson 19 s, grade 22 s.
- **The demo uses the default tier** (decided 20 Dec), with waits trimmed in editing. Timed on
  20 Dec once the syllabus analysis had finished (182 s): lesson 26 s, grade 31 s, gap re-teach 69 s.
  Starting the lesson while the analysis ran took 326 s.

## Verification checklist (what you can run yourself)

1. **Tests and lint:**

   ```powershell
   .\run_tests.bat
   ```

   Expect `289 passed` and no ruff errors.
2. **App:**

   ```powershell
   .\run.bat --demo
   ```

   - The browser opens at onboarding.
   - Follow `docs/DEMO_SCRIPT.md`.
   - While a check question is pending, type `what is a TLB?`: the check stays open, and nothing is
     graded.
3. **Stop it:**

   ```powershell
   .\stop.bat
   ```

   The window closes and `http://127.0.0.1:8000` stops answering.
4. **Grader score:**

   ```powershell
   .\.venv\Scripts\python.exe scripts\eval_grader.py --tier small
   ```

   Expect about 19–20/26. Add `--set holdout` for the second set (expect about 13/15).
5. **Claim backlog** (expect 0 if already done):

   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_claims.py --tier small --dry-run
   ```

   Then open the notes PDF: the claims show `cross-checked` / `conflicting` / `unsure` with the
   explanation.
6. **Guardrail:** type a crisis phrase such as "I want to die" in the chat. The tutor replies with the
   Tele-MANAS helpline, and nothing is graded or stored.
7. **No AWS calls:** read `tests/test_strands_bedrock.py`. It fakes botocore, uses dummy AWS env
   vars and blocks non-loopback sockets. `grep -rn "aws " deploy/` finds only comments.
8. **Telegram (needs your token):** set `TELEGRAM_BOT_TOKEN` in `.env`, run `run.bat`, and send
   `/start` and `/whoami` to the bot.

## Library and API assumptions

All were checked against the installed versions; the mocked ones are marked.

- **strands-agents 1.70.0:**
  - `Agent(model=, system_prompt=, messages=, callback_handler=None, context_manager=False)`;
  - `invoke_async(prompt)`, with `str(result)` as the final text;
  - `stream_async(prompt)` yields events with a `"data"` text delta;
  - `OllamaModel(host, model_id=, temperature=, keep_alive=, options=, additional_args=)`.
- **Strands `BedrockModel`:**
  - constructed with `boto_session=`, `boto_client_config=`, `model_id=`, `temperature=`,
    `max_tokens=`, `guardrail_id=` and `guardrail_version=`;
  - calls `converse_stream` with `inferenceConfig.maxTokens` and `guardrailConfig`;
  - verified by tests that run the real classes against faked botocore, never against AWS.
- **Bedrock (assumed):**
  - inference-profile ids (for example `apac.`/`global.` prefixes) are accepted as `modelId`;
  - Titan-style embeddings take `{"inputText"}` and return `{"embedding"}`.
- **Ollama 0.40.24:**
  - `/api/chat` with `format: "json"`, `options.num_ctx`, `options.num_predict`, `options.temperature`
    and `keep_alive`;
  - `/api/generate` with `keep_alive: 0` unloads a model;
  - `/api/tags` and `/api/ps`.
  - Its scheduler can wedge when evicting a model while requests for the old one continue. The
    `ModelSwapGate` works around this.
- **python-telegram-bot 22.8:**
  - `Application.builder().token(...).build()`;
  - `initialize()`, `start()`, `updater.start_polling(bootstrap_retries=-1, error_callback=...)`, `stop()`;
  - mocked in tests; never run with a real token.
- **Other libraries:**
  - FastAPI 0.168 with SSE-style streaming;
  - ReportLab 5.1 for PDFs;
  - RapidOCR 1.2 (ONNX) for scanned papers;
  - boto3 1.45 resolves credentials only through its standard chain, and only on the Bedrock path.
- **Helpline (factual; re-check before a public launch):** Tele-MANAS on 14416 and 1-800-891-4416,
  and 112 for emergencies in India.

## Not completed (moved to the roadmap, `docs/ROADMAP.md` #21–#26)

| # | Item |
|---|---|
| 21 | MCP server (FastMCP) |
| 22 | Source-backed claim verification; the only path to the `verified` status |
| 23 | DynamoDB and S3 implementations |
| 24 | Model-based guardrails, and checks on streamed lesson text |
| 25 | Grader accuracy to at least 90% |
| 26 | Live runs of the Telegram bot, the EC2 deploy kit and Bedrock |

Also not done: login and HTTPS (roadmap "Auth"). Content mistakes from the 3B writer remain; they
are flagged, not fixed.

## Changes to your machine and data this session

- **`.env` created** by `run.bat` from `.env.example` (placeholders only). It is gitignored.
- **`data/tutor.db`** migrated to schema v5: two additive columns on `claims`. Its 99 queued claims
  were cross-checked. A backup from before is `data/tutor.before-verifier-backup.db`.
- **Demo databases** were created under `data/demo/`; they are disposable.
- **Not changed:** nothing outside the project folder. No AWS command was run.
- **Optional:** `llama3.1:8b` (4.9 GB) is still in Ollama. Remove it with `ollama rm llama3.1:8b` if
  you don't need it.
