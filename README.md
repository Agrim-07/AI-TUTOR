# ❄ Winter Study Tutor

*Make your winter break count before the next semester.*

A study tutor for college students (18+) and exam aspirants (GATE, SSC CGL, CAT). It works like this:

1. It learns who you are, and reads your syllabus and previous-year question papers (PYQs).
2. It plans your study time.
3. It teaches in small chunks and checks understanding in your own words (not recall).
4. It maps PYQs from any subject code onto your syllabus.
5. It produces PDFs: notes, Q&A, PYQs by topic, and marks-aware solutions.

You can use it through a web chat or a Telegram bot. Built for AWS Winter Hacks.

**Bedrock access pending on my account; Strands Agents is the AWS component.**

- [Strands Agents](https://strandsagents.com), the AWS open-source agent SDK, runs teaching, grading
  and PYQ solutions as agents. Locally it uses Strands' `OllamaModel`.
- Bedrock is one setting away: `MODEL_PROVIDER=bedrock` runs every job as a Strands Agent on Strands'
  `BedrockModel`. That path is mock-tested only, and no AWS call has been made.
- The deployment target is one **Amazon EC2** instance (see [Deployed on AWS EC2](#deployed-on-aws-ec2)).

**What works today, what is mock-tested only, and what moved to the roadmap:** [docs/STATUS.md](docs/STATUS.md).

## Quick start (Windows)

You need **Python 3.11+** and **[Ollama](https://ollama.com/download)**.

```powershell
.\run.bat --pull
```

- **First run:** creates `.venv` inside the project and installs the requirements there. It also
  creates `.env` from `.env.example`.
- **Ollama:** started if it is installed but not running.
- **Models:** pulls the tier's models (several GB, only with `--pull`). Without `--pull`, a missing
  model is reported with the exact `ollama pull` command.
- **Then:** opens the web chat at <http://127.0.0.1:8000/>.

Other runs:

```powershell
.\run.bat --demo
```

Add `--tier small` to either command for faster, simpler answers on a weak machine.

`--demo` starts on a fresh, empty demo database (`data\demo\<time>\`). Old history never
appears on screen. [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) is the 3-minute demo using it.

```powershell
.\stop.bat
```

`stop.bat` stops only the processes `run.bat` started; Ollama keeps running.

```powershell
.\run_tests.bat
```

`run_tests.bat` runs lint and the full test suite. All model and network calls are mocked, so it
needs no Ollama, AWS or Telegram.

**Telegram:** put a token from @BotFather in `.env` as `TELEGRAM_BOT_TOKEN`. Optionally restrict it
with `TELEGRAM_ALLOWED_USER_IDS`; send the bot `/whoami` to see your id. `run.bat` then also starts the
bot in its own window and reports whether it connected. To start only the bot:
`.\.venv\Scripts\python.exe -m tutor.channels.telegram`. Its log (tokens redacted) is
`data\logs\telegram.log`. Run one bot per token. Telegram messages pass through Telegram's servers (see
[docs/PRIVACY.md](docs/PRIVACY.md)).

## Model tiers (`MODEL_TIER` in `.env`)

| Tier | Writer / teaching | Assessor (grading) | PYQ mapping | Fits |
|---|---|---|---|---|
| `small` | qwen2.5:3b | llama3.2:3b | llama3.2:3b | 4 GB GPU, fastest |
| `default` | qwen2.5:7b | llama3.2:3b | qwen2.5:7b | 4 GB GPU + RAM, slower and better text; **what the demo and the EC2 deployment use** |
| `quality` | qwen2.5:7b | llama3.1:8b | qwen3:8b | needs more memory; `run.bat --tier quality --pull` fetches qwen3:8b |

- **Embeddings:** `nomic-embed-text` on every tier.
- **Two model families:** writer and assessor come from different families, so the grader does not
  share the writer's blind spots.
- **Where it's configured:** the router in `config/model_router.yaml` maps each job to a role and each
  role to a model.

## Architecture

```mermaid
flowchart LR
    subgraph channels["Channels (adapters)"]
        WEB["Web chat<br/>FastAPI + HTML/JS<br/>streaming"]
        TGB["Telegram bot<br/>own process"]
    end
    subgraph core["Tutor core (channel-agnostic)"]
        SVC["TutorService<br/>profile · syllabus · plan · PDFs"]
        TEACH["TeachingHandler<br/>chunks · checks · gap re-teach<br/>memory layers · reply intent"]
        PYQ["PYQ service<br/>OCR · split · map · solutions"]
    end
    subgraph llm["Model layer"]
        ROUTER["ModelRouter<br/>job → role → model"]
        RP["RoutingProvider"]
        STR["Strands Agents<br/>OllamaModel / BedrockModel"]
        DIR["Direct Ollama<br/>(JSON jobs, embeddings)"]
        GATE["ModelSwapGate<br/>one model in a 4 GB GPU"]
    end
    OLL["Ollama<br/>local models"]
    BED["Amazon Bedrock<br/>(MODEL_PROVIDER=bedrock)"]
    DB[("SQLite (WAL)<br/>+ per-user uploads<br/>+ PDFs")]
    WEB --> SVC
    TGB --> SVC
    SVC --> TEACH
    SVC --> PYQ
    TEACH --> ROUTER
    PYQ --> ROUTER
    ROUTER --> RP
    RP --> STR
    RP --> DIR
    STR --> GATE
    DIR --> GATE
    GATE --> OLL
    STR -.-> BED
    SVC --> DB
```

- **Channels** only translate messages. Both call the same `TutorService` and share one database.
- **The router** decides which model runs each job (teaching, assessment, PYQ mapping and so on).
  `RoutingProvider` sends each call to its backend by a model-id prefix. Teaching, assessment and
  solutions go through **Strands Agents**; JSON extraction and embeddings call Ollama directly.
- **Grading is checked in code:** the model judges each required idea and must quote the student's
  words as evidence. Code verifies the quote is really in the answer and applies the verdict rules.
  A misconception is recorded only if the student's own words state it.
- **Non-answers are not graded.** While a check is pending, "next", "teach me paging", "what is a
  TLB?", "ok" or unrelated chat are recognised and handled. Nothing is recorded for them.
- **Claims are cross-checked:** factual statements in each lesson are extracted and judged in the
  background by the verifier model, a different family from the writer. They are labelled
  `cross-checked`, `conflicting` or `unsure` in the notes PDF, and never `verified`: that label is
  reserved for a source-backed check.
- **Memory layers** (A–D) change only on independent evidence: two answers to different questions,
  at least an hour apart. Each change is logged with its reason.
- **Guardrails (Stage 9, rules only):** every chat message is checked before any model sees it
  (`config/guardrails.yaml`):
  - crisis language gets a caring reply with India's Tele-MANAS helpline (14416) instead of
    tutoring, and is never graded or stored;
  - attempts to extract the hidden instructions get a plain refusal;
  - oversized messages are pointed to file upload.
  Complete replies are also held back if they leak prompt text or secret-shaped strings. The phrase
  lists miss paraphrases, and streamed lesson text is not checked token by token.
- **Privacy:** uploads are stored per user and deletable, and are never used for training.
  Uploaded and fetched text is treated as data, never as instructions (see `docs/PRIVACY.md`).

## What runs where (local)

| Where | What |
|---|---|
| Your machine | web app, Telegram bot process, Ollama and its models, SQLite database, uploads, PDFs |
| Telegram's servers | only if you enable the bot: messages and files sent to it |
| AWS | nothing by default. With `MODEL_PROVIDER=bedrock`, prompts and answers go to Bedrock in `BEDROCK_REGION` |
| Hosted OpenAI-compatible API | only if you set `OPENAI_API_KEY` and route jobs to it |

## Switching providers (one setting)

| `.env` | Effect |
|---|---|
| `MODEL_PROVIDER=ollama` (default) | local models, Strands on `OllamaModel` for teaching, grading and solutions |
| `MODEL_PROVIDER=bedrock` | every job as a Strands Agent on `BedrockModel`. Set `BEDROCK_REGION` and `BEDROCK_*_MODEL_ID` (inference-profile ids work). Credentials come only from the standard boto3 chain; the app never stores keys. |
| `MODEL_PROVIDER=openai_compatible` | any OpenAI-compatible API (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_*_MODEL_ID`) |

## Honest limits

- **Speed:** on an RTX 3050 (4 GB), a turn takes about 20–25 s on the small tier and 25–70 s on the
  default tier. On the default tier, wait for `Deep analysis: done` (about 3 minutes) before the first
  lesson: starting at once took over 5 minutes in a test.
  The first lesson after loading a syllabus can take longer, because deep analysis runs in the
  background.
- **Grading accuracy is modest.** On the 26-answer eval set, llama3.2:3b scores 19–20/26 (73–77%).
  Most misses are one level off ("partly" vs "understood"), but 2 of the 7 wrong answers in that set
  still earn credit they should not. See
  [docs/GRADER_COMPARISON.md](docs/GRADER_COMPARISON.md).
- **3B models make content mistakes.** Lessons can contain errors. Factual claims in each lesson are
  extracted and **cross-checked** in the background by a second model family (a minimal Verifier, see
  [docs/VERIFIER.md](docs/VERIFIER.md)). That cross-check is a useful flag, but it is not proof. Its
  own corrections are sometimes wrong, and nothing is checked against a cited source yet. The PDFs
  label all of this.
- **Not tested against the real services:**
  - Bedrock: mock-tested only (access pending).
  - Telegram: connects and answers with a real token, including lessons and uploads (20 Dec). The fix for
    queued messages is checked live on the web, and on Telegram with fakes only.
  - The EC2 deploy kit: written and syntax-checked, not yet run on a real instance.
- **Not built:**
  - the MCP server (FastMCP);
  - DynamoDB and S3 storage (settings and interfaces exist; SQLite and local files are used);
  - model-based guardrails: Stage 9 is rules only (see below);
  - login (the web app uses an anonymous per-browser id, which is not authentication; the sign-in
    design is in [docs/ROADMAP.md](docs/ROADMAP.md)).
- **No HTTPS.** Keep the web app on 127.0.0.1, or reach it through an SSH tunnel.

## Deployed on AWS EC2

One CPU-only EC2 instance (Ubuntu 24.04, x86_64, 8 vCPU, 16 GiB+) runs the whole system. The data
stays on that instance, and models run there.

```mermaid
flowchart LR
    subgraph laptop["Student / judge"]
        B["Browser<br/>http://localhost:8000"]
        T["Telegram app"]
    end
    TG["Telegram Bot API"]
    subgraph ec2["Amazon EC2 · Ubuntu 24.04 · 8 vCPU · CPU only"]
        direction TB
        W["ai-tutor-web<br/>FastAPI web app<br/>127.0.0.1:8000"]
        BOT["ai-tutor-telegram<br/>bot (long polling)"]
        CORE["Tutor core<br/>Strands Agents: writer, assessor, solutions<br/>planner · PYQ mapper · PDFs"]
        O["Ollama · 127.0.0.1:11434<br/>qwen2.5:7b · llama3.2:3b · nomic-embed-text"]
        D[("SQLite (WAL) + uploads + PDFs<br/>/opt/ai-tutor/data · EBS")]
        W --> CORE
        BOT --> CORE
        CORE --> O
        CORE --> D
    end
    B -- "SSH tunnel (port 22 only)" --> W
    T --> TG
    BOT -- "outbound HTTPS polling" --> TG
```

| Runs where | What |
|---|---|
| EC2 instance | web app, Telegram bot, Ollama + default-tier models, SQLite database, uploads, generated PDFs |
| Telegram's servers | chat messages and files sent to the bot, in transit (see `docs/PRIVACY.md`) |
| Your laptop | only a browser, plus an SSH tunnel to reach the web app |
| Not used | Bedrock and other hosted model APIs; no AWS credentials are on the instance |

- **Network:** only SSH (22) is open, and the web app is reached through an SSH tunnel. Ollama
  listens on loopback.
- **Processes:** two systemd services run as an unprivileged user and share one SQLite database in
  WAL mode.
- **Models:** the default tier (qwen2.5:7b writes, llama3.2:3b assesses). Change it with
  `sudo bash deploy/setup.sh --tier small`, which updates `MODEL_TIER` and pulls that tier's models.
- **Memory:** `OLLAMA_ONE_CHAT_MODEL=false`, because the instance's RAM holds the writer and assessor
  models together, so nothing is swapped between teaching and grading.

**How to deploy:** see [deploy/README.md](deploy/README.md). It covers:

- launching the instance;
- copying the repo (`git archive` + `scp`);
- `sudo bash deploy/setup.sh`;
- setting `.env` on the server;
- the smoke test;
- tunnel or security-group access.

**Honest limits of the deployment:**

- Inference is CPU-only with a 7B writer, so a teaching turn can take minutes. `--tier small` is
  faster. Measure it with `scripts/smoke_turn.py` on the instance.
- There is no HTTPS and no login yet. Use the SSH tunnel; sign-in is a Phase 2 roadmap item.
- The deploy kit was written and syntax-checked on Windows. It has not yet been run on a real EC2
  instance.
