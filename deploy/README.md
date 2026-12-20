# Deploying on AWS EC2 (one CPU instance)

One Ubuntu EC2 instance runs everything: the web app, the Telegram bot and Ollama with the
default-tier models (qwen2.5:7b writer, llama3.2:3b assessor). No Bedrock, no other AWS service, and no AWS credentials on the instance.

Nothing in this folder runs AWS commands. You create the instance yourself in the AWS console
(step 1). Everything after that happens over SSH on the instance.

## 1. Launch the instance (AWS console)

| Setting | Value |
|---|---|
| AMI | Ubuntu Server 24.04 LTS, 64-bit (x86) |
| Instance type | 8 vCPU, x86_64, **16 GiB RAM or more**: e.g. `c7i.2xlarge` (16 GiB) or `m7i.2xlarge` (32 GiB) |
| Storage | 40 GiB gp3, encrypted |
| Key pair | a new key pair (download the `.pem` once; never commit it) |
| Security group, inbound | **SSH (22) from My IP only.** Nothing else. |
| IAM instance profile | **none** (the app makes no AWS calls) |
| Metadata | IMDSv2 required (the console default) |

Why 16 GiB: the writer (qwen2.5:7b, 5.0 GiB), assessor (llama3.2:3b, 2.7 GiB) and embedding model
(nomic-embed-text, about 0.3 GiB) stay loaded together: about 8 GiB, measured CPU-only with the app's
6144-token context. The app, OCR and the OS need the rest. 32 GiB leaves comfortable headroom. That is also why the server
`.env` sets `OLLAMA_ONE_CHAT_MODEL=false`: the model-swap gate is only needed on a 4 GB laptop GPU.

Speed: this is CPU inference with a 7B writer, so expect about a minute or more per lesson. One smoke
test on a `c6i.2xlarge` (20 Dec 2026, default tier, models loaded, nothing else running) took 76 s for a
100-word lesson with its question, and 18 s to grade the answer. It will be slower while deep analysis
runs. Run the smoke test (step 4) on your own instance. `--tier small` is faster.

After a syllabus is loaded, its analysis runs in the background on the same CPU. Wait until the side
panel shows `Deep analysis: done` before the first lesson.

## 2. Copy the code to the server

On your laptop, in the project folder (PowerShell). Commit first: `git archive` packs committed files
only, so `.env`, `data/`, `.venv/` and local config never leave your laptop.

```powershell
git archive --format=tar.gz -o ai-tutor.tar.gz HEAD
```

```powershell
scp -i C:\path\to\tutor-key.pem ai-tutor.tar.gz ubuntu@<PUBLIC-IP>:~/
```

If OpenSSH refuses the key because its permissions are too open, restrict the file to your Windows
user once:

```powershell
icacls C:\path\to\tutor-key.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"
```

## 3. Install on the server

```bash
ssh -i C:\path\to\tutor-key.pem ubuntu@<PUBLIC-IP>
mkdir -p ~/ai-tutor-src && tar -xzf ~/ai-tutor.tar.gz -C ~/ai-tutor-src
cd ~/ai-tutor-src && sudo bash deploy/setup.sh
```

`deploy/setup.sh` (about 10 minutes, mostly model downloads):

1. installs Python 3, venv and the libraries the OCR needs;
2. creates a system user `tutor` and copies the code to `/opt/ai-tutor` (root-owned, read-only to
   the services; only `/opt/ai-tutor/data` is writable);
3. installs Ollama with its official installer, bound to `127.0.0.1` only, and pulls the models that
   `config/model_router.yaml` lists for the configured tier;
4. creates the venv and installs `requirements.txt`;
5. on the first run only, creates `/opt/ai-tutor/.env` from `.env.example` with `MODEL_TIER=default`,
   `OLLAMA_ONE_CHAT_MODEL=false`, `OLLAMA_TIMEOUT_SECONDS=900` and `WEB_HOST=127.0.0.1` (mode 640, owner root, group tutor);
6. installs and starts the systemd services `ai-tutor-web` and, if a token is set, `ai-tutor-telegram`,
   then waits for `/api/health`.

It makes no AWS API calls. Re-running it deploys a new version and keeps `.env` and `data/`.

**Changing the model tier** (`small`, `default` or `quality`): this sets `MODEL_TIER` in the server's
`.env`, pulls that tier's models and restarts the services.

```bash
cd ~/ai-tutor-src && sudo bash deploy/setup.sh --tier small
```

Without `--tier`, an existing `.env` keeps its tier. If you set this server up earlier with the small
tier, run it once with `--tier default`, and check that its `.env` has `OLLAMA_ONE_CHAT_MODEL=false` and
`OLLAMA_TIMEOUT_SECONDS=900`.

## 4. Configure `.env` on the server, then smoke-test

Edit the server's own `.env`. Do **not** copy your laptop's `.env`: it may hold keys the server does
not need.

```bash
sudo nano /opt/ai-tutor/.env
```

For the Telegram bot, set `TELEGRAM_BOT_TOKEN` (from @BotFather) and `TELEGRAM_ALLOWED_USER_IDS`.
To find your numeric id, send `/whoami` to the bot; it answers everyone. Then:

```bash
cd ~/ai-tutor-src && sudo bash deploy/setup.sh --skip-models
```

The smoke test runs one real teach + grade turn on a throwaway database and prints the timings:

```bash
sudo -u tutor -H /opt/ai-tutor/.venv/bin/python /opt/ai-tutor/scripts/smoke_turn.py --timeout 900
```

## 5. Open the web app

### Option A (recommended): SSH tunnel, nothing opened to the internet

The web app listens on `127.0.0.1:8000` on the server. Forward it to your laptop:

```powershell
ssh -i C:\path\to\tutor-key.pem -N -L 8000:127.0.0.1:8000 ubuntu@<PUBLIC-IP>
```

Then open <http://localhost:8000> on your laptop. Close the tunnel with Ctrl+C. Anyone who needs
access (e.g. a judge) needs SSH access too.

### Option B: a restricted security group (plain HTTP)

Use this only if viewers cannot use SSH:

1. In `/opt/ai-tutor/.env` set `WEB_HOST=0.0.0.0`, then
   `sudo systemctl restart ai-tutor-web`.
2. In the console, add an inbound rule **TCP 8000 from each viewer's IP as /32**. Never `0.0.0.0/0`.
3. Viewers open `http://<PUBLIC-IP>:8000`.
4. Remove the rule and set `WEB_HOST=127.0.0.1` again when the demo is over.

Know the limits of option B:

- Traffic is unencrypted HTTP.
- The app has no login yet; identity is a random per-browser id (sign-in is a Phase 2 roadmap item).
- Every allowed viewer can use the instance's models.

The Telegram bot needs no inbound port: it polls Telegram outbound.

## 6. A clean database for the demo

```bash
sudo -u tutor -H /opt/ai-tutor/.venv/bin/python /opt/ai-tutor/scripts/fresh_demo.py --name judges
```

Then point the server at it in `/opt/ai-tutor/.env` and restart both services:

```
SQLITE_PATH=/opt/ai-tutor/data/demo/judges/tutor.db
DATA_DIR=/opt/ai-tutor/data/demo/judges
```

```bash
sudo systemctl restart ai-tutor-web ai-tutor-telegram
```

## Operations

| Task | Command |
|---|---|
| Status | `systemctl status ai-tutor-web ai-tutor-telegram ollama` |
| Logs | `journalctl -u ai-tutor-web -f` (bot tokens are redacted from log lines) |
| Loaded models | `ollama ps` |
| Restart | `sudo systemctl restart ai-tutor-web ai-tutor-telegram` |
| Update | commit; repeat step 2; on the server `rm -rf ~/ai-tutor-src`, unpack again, `sudo bash deploy/setup.sh --skip-models` |
| Stop paying | stop the instance in the console when you are not demoing (the EBS volume keeps the data) |

## Security notes

- The instance needs no AWS credentials. Never copy `~/.aws` to it, and attach no IAM role.
- Only SSH is open by default. Ollama listens on loopback only.
- The services run as the unprivileged `tutor` user, with a read-only system (`ProtectSystem=strict`).
- `.env` is mode 640 (root:tutor).
- Data stays on the instance's EBS volume, in the owner's AWS account; see `docs/PRIVACY.md`.
