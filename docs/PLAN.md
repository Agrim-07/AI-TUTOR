# Stage 1 — Build plan

Theme: *"Make your winter break count before the next semester."*

## Defaults chosen

| Decision | Choice | Why |
|---|---|---|
| Python | 3.11+ (machine has 3.13) | `StrEnum`, modern typing |
| Default local model | `qwen2.5:7b` (4.7 GB) | reliable tool calling; runs split GPU/CPU on a 4 GB RTX 3050 |
| Small fallback | `qwen2.5:3b` / `llama3.2:3b` | fit fully in 4 GB VRAM; llama3.2 is a different family, used as Assessor/Verifier |
| Quality tier | `qwen3:8b` (strong), `llama3.1:8b` (verifier/assessor) | slower, two model families |
| Embeddings | `nomic-embed-text` (274 MB) | local, small |
| Context | 6144 tokens (`LLM_CONTEXT_TOKENS`) | within the 4–8 K budget for this GPU |
| Agent framework | Strands Agents (`strands-agents[ollama]`), `OllamaModel` / `BedrockModel` | AWS open source; same agent code for local and Bedrock |
| Tools | MCP server via FastMCP (`mcp` package), consumed by Strands `MCPClient` | tools reusable outside the app |
| Web | FastAPI + plain HTML/CSS/JS, streaming over Server-Sent Events | no build step |
| Telegram | python-telegram-bot, polling | no public URL needed |
| Storage | SQLite (default), DynamoDB via boto3 (mock-tested) | local-first, AWS-ready |
| PDFs | ReportLab | pure Python, installs cleanly on Windows |
| OCR | RapidOCR (ONNX runtime) — to verify in Stage 6 | pip-only, no Tesseract binary |
| Diagrams | Mermaid in web UI; matplotlib images for PDF/Telegram | no Graphviz binary needed |

## Folder structure

```
AI-TUTOR/
├─ run.bat / stop.bat / run_tests.bat         (Stage 12)
├─ pyproject.toml, requirements*.txt, .env.example
├─ config/
│  ├─ model_router.yaml        job → role → model id per provider/tier
│  ├─ mark_bands.yaml          answer length/structure per marks (Stage 6)
│  └─ exams/gate_cse.yaml      exam = config file, not code (Stage 10)
├─ samples/                    demo syllabus, PYQs, open-licensed book excerpt
├─ src/tutor/
│  ├─ config/settings.py       typed settings (.env)
│  ├─ domain/models.py         value objects (Profile, Topic, GradeResult, Provenance…)
│  ├─ llm/                     LLMProvider, OllamaProvider, BedrockProvider, ModelRouter
│  ├─ repositories/            interfaces + sqlite/ + dynamodb/
│  ├─ curriculum/              Curriculum, CollegeSubjectCurriculum, ExamCurriculum, scope merge
│  ├─ ingestion/               text extraction, OCR, topic extraction, deep analysis job
│  ├─ planning/                backwards-from-deadline planner
│  ├─ teaching/                chunker, TeachingMove impls, session control, mastery
│  ├─ assessment/              question generation, rubric grader, eval set
│  ├─ pyq/                     splitter, matcher, dedup, grouping, solutions
│  ├─ knowledge/               KnowledgeSource impls, trust tiers, verified cache
│  ├─ verification/            claim extraction, verifier, quote verification
│  ├─ agents/                  Agent interface + Router, Researcher, Writer, Assessor, Verifier, Presenter
│  ├─ orchestration/           Strands multi-agent wiring (kept apart from agent logic)
│  ├─ guardrails/              rule + LLM checks, Bedrock Guardrails option, rate limiting
│  ├─ rendering/               DocumentRenderer (ReportLab), DiagramRenderer
│  ├─ mcp_server/              FastMCP tools (search, PYQ, plan, PDF, profile)
│  ├─ core/tutor_service.py    channel-agnostic TutorService (user_id, message) → reply stream
│  ├─ channels/                ChannelAdapter, web/, telegram/
│  └─ app.py                   composition root (dependency injection)
├─ tests/
└─ docs/                       generator script, Markdown + PDFs
```

## Key interfaces (in code now)

- `llm/base.py` — `LLMProvider.complete / stream / embed`
- `llm/router.py` — `ModelRouter.model_for(Job)`; Bedrock ids come only from env; `strands_jobs` in
  `config/model_router.yaml` (teaching, assessment, solutions) get a `strands:` prefix on the Ollama provider
- `llm/strands_provider.py` — `StrandsOllamaProvider`: those jobs run as Strands Agents on `OllamaModel`
  (moved forward from Stage 8; tool-using agents, MCP and the Verifier still come in Stage 8)
- `llm/ollama_gate.py` — `ModelSwapGate`: one resident Ollama chat model, switched by drain + unload
  (works around an Ollama scheduler wedge on 4 GB GPUs); shared by the direct and Strands paths
- `repositories/base.py` — `ProfileRepository`, `SessionStateRepository`, `MasteryRepository`, `TraceRepository`, `CacheRepository`
- `curriculum/base.py` — `Curriculum.curriculum_id / scope_topics / marking_pattern / knowledge_source_ids`
- `knowledge/base.py` — `KnowledgeSource.search(user_id, query)` with `priority` and `shareable`
- `agents/base.py` — `Agent.run(AgentInput) -> AgentOutput`
- `channels/base.py` — `ChannelAdapter`, `TutorPort.handle(InboundMessage)`
- `guardrails/base.py` — `Guardrail.check_input / check_output`
- `teaching/moves.py` — `TeachingMove.applies / instruction`
- `rendering/base.py` — `DiagramRenderer`, `DocumentRenderer`

## Request flow (target)

```
Web / Telegram adapter ─► TutorService ─► Guardrails ─► Router agent
   ├─ profile flow  ─► ProfileRepository
   ├─ teach flow    ─► Researcher (saved analysis + sources) ─► Writer (stream) ─► Verifier ─► Presenter
   │                   └─ Assessor (rubric grading) ─► MasteryRepository
   └─ PYQ / PDF     ─► MCP tools ─► DocumentRenderer
```
