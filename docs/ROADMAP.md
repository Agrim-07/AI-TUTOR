# Roadmap: deferred and Phase 2 ideas

Nothing here is built in Phase 1. Each idea is recorded with phase, priority and the Phase 1
pieces it builds on, so it can be added later without a rewrite.

Priority: **P1** = next after the hackathon, **P2** = valuable, **P3** = exploratory.

| # | Idea | Phase | Priority | Depends on (Phase 1 pieces) | Notes |
|---|------|-------|----------|-----------------------------|-------|
| 1 | **Global verified correction registry** with regeneration and rollback | 2 | P1 | Verifier, verified-knowledge cache, trace store, "this looks wrong" flags | A correction confirmed by the Verifier against open sources is stored once, globally; affected cached explanations and PDFs are regenerated; every change is versioned so it can be rolled back. User uploads never enter the registry. |
| 2 | **Full prerequisite verification (full P07)** | 2 | P1 | Concept entity with `prerequisites`, deep analysis, memory layers | Before teaching a concept, check each prerequisite's memory layer; probe weak ones with a short diagnostic. Phase 1 stores prerequisites only. |
| 3 | **Session-pattern learning** | 2 | P2 | Session handling (timezone, inactivity), trace store | Learn when a user studies best and how long sessions run; adapt chunk size and reminders. Opt-in only. |
| 4 | **Mixed-subject revision mode** | 2 | P2 | Review schedule per subject, revision dashboard | A voluntary mode that interleaves due items across the user's subjects. Phase 1 deliberately never mixes subjects. |
| 5 | **Student-as-teacher mode** | 2 | P2 | Assessor rubric grading, concept rubrics | The student explains a concept to a "confused learner" agent; the rubric grades coverage and accuracy. |
| 6 | **Debate arena** | 2 | P3 | Writer, Verifier, discuss-style questions | The student argues a position (e.g. "paging vs segmentation"); an agent argues the other side; Verifier checks factual claims on both sides. |
| 7 | **Confidence calibration** | 2 | P2 | Attempt log, assessor verdicts | Ask "how sure are you?" before grading; track over/under-confidence per concept and show calibration curves. |
| 8 | **Adaptive explanation selection** | 2 | P2 | TeachingMove interface, attempt log, memory layers | Learn which teaching moves (analogy, worked example, diagram…) work best per user and per concept type. |
| 9 | **Prerequisite-aware "knowledge domino" diagnosis** | 2 | P2 | Concept prerequisites, misconception records | When a concept keeps failing, trace back through prerequisites to the root gap. Cross-subject checks are **offered** to the student, never run automatically. |
| 10 | **Video teacher mode** | 2 | P3 | Writer, DiagramRenderer, teaching moves | A talking-head or whiteboard teacher that narrates a chunk. |
| 11 | **Competitive-exam debate and group discussion** practice | 2 | P3 | Debate arena, ExamCurriculum | GD/interview practice for CAT and similar exams. |
| 12 | **Video and voice explainers** (animated, whiteboard, TTS) | 2 | P2 | DiagramRenderer, Presenter agent | Rendered per chunk; cached per concept for open-source content only. |
| 13 | **YouTube recommender with stuck-topic analysis** | 2 | P2 | Memory layers C/D, misconception records, WebSource | Recommend a video only when a concept is stuck in layer C or D; record why. |
| 14 | **WhatsApp and Discord adapters** | 2 | P1 | `ChannelAdapter`, `TutorPort` | One new adapter class each; no core changes. |
| 15 | **Official library integration** | 2 | P2 | KnowledgeSource interface, UserBookSource | Only via official library APIs/partners; Phase 1 never automates library logins or stores library credentials. |
| 16 | Spaced repetition with full FSRS tuning per user | 2 | P2 | Review schedule table, attempt log | Phase 1 ships a basic scheduler (see Stage notes). |
| 17 | Exam-calendar planner, timed full mock tests, trend analysis | 2 | P2 | Planner, PYQ mapper, mock exam (P04 minimal) | Phase 1 mock exam is one unit/topic, untimed. |
| 18 | College-specific PYQ weighting | 2 | P2 | PYQ mapper frequencies, subject scope (institution) | Weight by the user's own institution's papers. |
| 19 | AWS deployment (Bedrock, Lambda, API Gateway, DynamoDB, S3, Cognito, Amplify) | 2 | P1 | BedrockProvider, DynamoDB repositories, S3 storage (mock-tested in Phase 1) | See the AWS migration guide. |
| 20 | Fine-tuning on logged traces | 2 | P3 | Trace store | Excludes every user upload and every user response; opt-in only. |
| 21 | **MCP server (FastMCP)** exposing tutor tools to other agents | 1→roadmap | P1 | Tutor core services, Strands `MCPClient` | Planned for Stage 8; not built by the 20 Dec deadline. |
| 22 | **Source-backed claim verification** (open textbooks, lecture notes, with citations); the only path to `verified` | 1→roadmap | P1 | Minimal Verifier (cross-check), claims table, `KnowledgeSource` | Today's 3B cross-check flags errors but its corrections can be wrong (docs/VERIFIER.md). |
| 23 | **DynamoDB and S3 implementations** of the repository and storage interfaces, mock-tested | 1→roadmap | P1 | Repository and storage interfaces, settings | Settings and interfaces exist; SQLite and local files are used everywhere. |
| 24 | **Model-based guardrails** (paraphrased crisis language, unsafe requests) and checks on streamed lesson text | 1→roadmap | P1 | `Guardrail` chain, rule guardrails (Stage 9), Bedrock Guardrails via `BEDROCK_GUARDRAIL_ID` | Stage 9 is rules only. |
| 25 | **Grader accuracy to at least 90%** on a larger eval set | 1→roadmap | P1 | Eval set (25 answers), grader comparison | Today 15–16/25 on llama3.2:3b. Try a stronger assessor (Bedrock or bigger GPU), better rubrics, and more cases. |
| 26 | **Live runs of the mock-tested paths**: a real Telegram bot token, the EC2 deploy kit on a real instance, Bedrock when access is granted | 1→roadmap | P1 | Telegram adapter, deploy/, StrandsBedrockProvider | All mock-tested or syntax-checked only. |

## Named proposals (P-codes; not implemented)

The P-codes are the proposal numbers used in planning (P01–P08 are in Phase 1). They are separate from
the row numbers in the table above.

| Code | Idea | Phase | Gate (start only when…) | Builds on | Notes |
|---|---|---|---|---|---|
| **P16** | **Learning Detective**: explains *why* a learner is stuck (missing prerequisite, a persistent misconception, careless slips or memory decay) and proposes one targeted action | 2 | Grader accuracy improves. Today the 25-answer eval set scores 15–16/25 with llama3.2:3b (19 Dec), and a diagnosis built on wrong verdicts would mislead. Target ≥ 90% on a larger eval set first. | Attempt log, misconception records (P01), memory layers (P05), concept prerequisites | Every diagnosis must cite the attempts it is based on (traceable, like layer reasons). Read-only: it suggests and never changes data on its own. |
| **P17** | **Exam Strategy Architect**: exam-specific strategy covering section order, time budget per question type, attempt/skip rules under negative marking, and a revision mix in the last days | 2 | Planner and PYQ mapper frequencies are stable (after Stage 6). | Planner (`build_plan`), `MarkingPattern` from exam config, PYQ topic frequencies, memory layers | Must use the official marking pattern from the exam config (verified) and label any heuristic as a heuristic. A minimal P04 mock exam feeds it accuracy and timing data. |
| **P18** | **Curiosity Engine**: captures side questions ("why does X work?") without derailing the plan | 2 (minimal slice is a gated Phase 1 candidate) | **Phase 1 minimal slice** after Stages 6–7 are done and tested. | Learner-request concepts, subject state, knowledge map | The minimal slice is three actions on a side question: **save** (stored as a learner-request item in the active subject), **dismiss**, and **explore and resume** (a short answer, then return to the exact step in the plan). It never pulls in another subject's content. The full version (interest profiles, recommendations) is Phase 2. |
| **Auth** | **Authentication**: Google and Microsoft sign-in | 2 | Hosted deployment (row 19) | `IdentityResolver` interface (in place), Cognito | OAuth 2.0 / OIDC authorization-code flow with PKCE, preferably through **Amazon Cognito** user pools with Google and Microsoft (Entra ID) as federated identity providers. Server-side sessions (HttpOnly, Secure, SameSite cookies; rotation; idle and absolute timeouts). CSRF protection: an OAuth `state` parameter on login, and CSRF tokens or SameSite on state-changing routes. HTTPS only (HSTS). Rate limiting per user and per IP on login and API routes. Map the IdP `sub` to an internal user id; never use the email as the key. Account linking and data deletion ("delete my account") reuse `delete_user`. |

### How authentication will plug in (already prepared)

- The web channel gets its user id only from an `IdentityResolver`
  (`src/tutor/channels/web/identity.py`), injected through `create_web_app(..., identity=...)`.
- The tutor core, repositories and other channels receive only a validated `user_id` string. They never
  see HTTP, tokens or credentials.
- Today's `DeviceIdResolver` reads an anonymous per-browser id from the `X-Tutor-Device` header. It
  isolates data between browsers but **is not authentication**, so it is acceptable only for the local
  demo on 127.0.0.1.
- Phase 2 adds an `OidcSessionResolver` that reads the server-side session set after the Cognito
  callback, plus `/auth/login`, `/auth/callback` and `/auth/logout` routes. Only `tutor.app` changes to
  wire it in.
- A test (`test_identity_comes_only_from_the_resolver`) proves that a swapped-in resolver works and that a
  `user_id` in the request body is ignored.

## Explicit non-goals for Phase 1

- No automatic cross-subject checks or revision; anything cross-subject is offered, never forced.
- No training or fine-tuning on student uploads or responses.
- No library logins or stored library credentials.
