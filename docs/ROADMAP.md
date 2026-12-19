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

## Explicit non-goals for Phase 1

- No automatic cross-subject checks or revision; anything cross-subject is offered, never forced.
- No training or fine-tuning on student uploads or responses.
- No library logins or stored library credentials.
