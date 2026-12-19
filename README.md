# ❄ Winter Study Tutor

*Make your winter break count before the next semester.*

A study tutor for college students (18+) and exam aspirants (GATE, SSC CGL, CAT). It works like this:

1. It learns who you are, and reads your syllabus and previous-year question papers (PYQs).
2. It plans your study time.
3. It teaches in small chunks and checks understanding in your own words (not recall).
4. It maps PYQs from any subject code onto your syllabus.
5. It produces PDFs: notes, Q&A, PYQs by topic, and marks-aware solutions.

You can use it through a web chat or a Telegram bot. Built for AWS Winter Hacks.

**AWS component:** [Strands Agents](https://strandsagents.com), the AWS open-source agent SDK, runs
teaching, grading and PYQ solutions as agents. The deployment target is **Amazon EC2**.

**Bedrock:** access is pending on my account. The app therefore runs open models through Ollama.
Bedrock is wired behind the same model router and mock-tested only.

> Setup, architecture details and the honest limits list are completed in Stage 12.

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
        O["Ollama · 127.0.0.1:11434<br/>qwen2.5:3b · llama3.2:3b · nomic-embed-text"]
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
| EC2 instance | web app, Telegram bot, Ollama + small-tier models, SQLite database, uploads, generated PDFs |
| Telegram's servers | chat messages and files sent to the bot, in transit (see `docs/PRIVACY.md`) |
| Your laptop | only a browser, plus an SSH tunnel to reach the web app |
| Not used | Bedrock and other hosted model APIs; no AWS credentials are on the instance |

- **Network:** only SSH (22) is open, and the web app is reached through an SSH tunnel. Ollama
  listens on loopback.
- **Processes:** two systemd services run as an unprivileged user and share one SQLite database in
  WAL mode.
- **Memory:** `OLLAMA_ONE_CHAT_MODEL=false`, because the instance's RAM holds the writer and assessor
  models together.

**How to deploy:** see [deploy/README.md](deploy/README.md). It covers:

- launching the instance;
- copying the repo (`git archive` + `scp`);
- `sudo bash deploy/setup.sh`;
- setting `.env` on the server;
- the smoke test;
- tunnel or security-group access.

**Honest limits of the deployment:**

- Inference is CPU-only, so each teaching or grading turn takes tens of seconds on the small tier.
  Measure it with `scripts/smoke_turn.py` on the instance.
- There is no HTTPS and no login yet. Use the SSH tunnel; sign-in is a Phase 2 roadmap item.
- The deploy kit was written and syntax-checked on Windows. It has not yet been run on a real EC2
  instance.
