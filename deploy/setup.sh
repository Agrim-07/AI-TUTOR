#!/usr/bin/env bash
# AI Study Tutor: set up (or update) one Ubuntu EC2 instance (CPU only, x86_64).
#
# Run ON THE SERVER, from the unpacked project folder:   sudo bash deploy/setup.sh
# Options: --tier small|default|quality   model tier (default: the one in .env; "default" on first run)
#          --skip-models                  do not pull models
#
# What it does (idempotent: re-run it to deploy a new version; .env and data/ are kept):
#   1. apt packages: Python 3 + venv, curl, rsync, zstd, and the libraries OpenCV needs for OCR
#   2. system user 'tutor'; code in /opt/ai-tutor (root-owned, read-only to the service)
#   3. Ollama (official installer), bound to 127.0.0.1 only; pulls the models of the configured tier
#   4. Python venv with the project's requirements
#   5. /opt/ai-tutor/.env from .env.example on first run (default tier: 7B writer; OLLAMA_ONE_CHAT_MODEL=false)
#   6. systemd services: ai-tutor-web (always) and ai-tutor-telegram (only if a token is set)
#
# It makes NO AWS API calls and needs no AWS credentials or instance role.
set -euo pipefail

APP_DIR=/opt/ai-tutor
APP_USER=tutor
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_MODELS=0
TIER=""  # empty: keep MODEL_TIER from an existing .env
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-models) SKIP_MODELS=1 ;;
    --tier) TIER="${2:-}"; shift || true
      case "$TIER" in small|default|quality) ;; *) echo "--tier needs small, default or quality" >&2; exit 2 ;; esac ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run with sudo: sudo bash deploy/setup.sh"
[[ -f "$SRC_DIR/pyproject.toml" && -f "$SRC_DIR/requirements.txt" ]] || die "run from the unpacked project folder"
[[ "$(uname -m)" == "x86_64" ]] || echo "WARNING: tested for x86_64; this machine is $(uname -m)"
grep -qi ubuntu /etc/os-release || echo "WARNING: written for Ubuntu; continuing anyway"

# ------------------------------------------------------------------ 1. packages
log "Installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3 python3-venv python3-pip curl ca-certificates rsync zstd libgl1
# OpenCV (used by the OCR library) needs GLib; the package was renamed in Ubuntu 24.04.
apt-get install -y -q libglib2.0-0t64 || apt-get install -y -q libglib2.0-0
python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version' \
  || die "Python 3.11+ is required (Ubuntu 24.04 ships 3.12)"

# ------------------------------------------------------------------ 2. user and code
log "Copying the app to $APP_DIR"
id -u "$APP_USER" >/dev/null 2>&1 \
  || useradd --system --home-dir "$APP_DIR/data/.home" --no-create-home --shell /usr/sbin/nologin "$APP_USER"
mkdir -p "$APP_DIR"
# Excluded paths are never copied and never deleted: the server keeps its own .env, data and venv.
rsync -a --delete \
  --exclude '.venv/' --exclude 'data/' --exclude '.env' --exclude '.git/' \
  --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.ruff_cache/' \
  "$SRC_DIR/" "$APP_DIR/"
chown -R root:root "$APP_DIR"
mkdir -p "$APP_DIR/data/.home/.cache"
chown -R "$APP_USER:$APP_USER" "$APP_DIR/data"
chmod 750 "$APP_DIR/data"

# ------------------------------------------------------------------ 3. Ollama
if ! command -v ollama >/dev/null 2>&1; then
  log "Installing Ollama with its official installer (https://ollama.com/install.sh)"
  installer="$(mktemp)"
  curl -fsSL -o "$installer" https://ollama.com/install.sh  # download fully before running it
  sh "$installer"
  rm -f "$installer"
fi
mkdir -p /etc/systemd/system/ollama.service.d
install -m 644 "$APP_DIR/deploy/systemd/ollama-override.conf" /etc/systemd/system/ollama.service.d/override.conf
systemctl daemon-reload
systemctl enable ollama >/dev/null
systemctl restart ollama
for _ in $(seq 1 30); do
  curl -fsS http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS http://127.0.0.1:11434/api/version >/dev/null || die "Ollama did not start (journalctl -u ollama)"

# ------------------------------------------------------------------ 4. Python venv
log "Creating the Python environment"
[[ -x "$APP_DIR/.venv/bin/python" ]] || python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install -q --upgrade pip
"$APP_DIR/.venv/bin/pip" install -q -r "$APP_DIR/requirements.txt"
"$APP_DIR/.venv/bin/pip" install -q -e "$APP_DIR"  # editable: the app finds config/ next to src/

# ------------------------------------------------------------------ 5. .env (first run only)
ENV_FILE="$APP_DIR/.env"
set_env() {  # set_env KEY VALUE: replace the line or append it
  if grep -q "^$1=" "$ENV_FILE"; then sed -i "s|^$1=.*|$1=$2|" "$ENV_FILE"; else echo "$1=$2" >> "$ENV_FILE"; fi
}
if [[ ! -f "$ENV_FILE" ]]; then
  log "Creating $ENV_FILE from .env.example (edit it to add a Telegram token)"
  cp "$APP_DIR/.env.example" "$ENV_FILE"
  set_env MODEL_PROVIDER ollama
  set_env MODEL_TIER default            # qwen2.5:7b writer, llama3.2:3b assessor
  set_env OLLAMA_HOST http://127.0.0.1:11434
  set_env OLLAMA_ONE_CHAT_MODEL false   # RAM holds writer and assessor together on this instance
  set_env OLLAMA_TIMEOUT_SECONDS 900    # a 7B model on CPU can need minutes for a long JSON reply
  set_env USE_STRANDS true
  set_env WEB_HOST 127.0.0.1            # reach it through an SSH tunnel (deploy/README.md)
  set_env WEB_PORT 8000
else
  log "Keeping the existing $ENV_FILE"
fi
if [[ -n "$TIER" ]]; then set_env MODEL_TIER "$TIER"; fi
chown root:"$APP_USER" "$ENV_FILE"
chmod 640 "$ENV_FILE"  # readable by the service, editable only with sudo, never world-readable

# ------------------------------------------------------------------ models
if [[ $SKIP_MODELS -eq 0 ]]; then
  # The model list comes from config/model_router.yaml (ollama provider, configured tier), so it
  # always matches what the app will ask for.
  tier="$(grep -E '^MODEL_TIER=' "$ENV_FILE" | cut -d= -f2 | awk '{print $1}')"
  tier="${tier:-default}"
  models="$(PYTHONDONTWRITEBYTECODE=1 "$APP_DIR/.venv/bin/python" - "$tier" <<'PY'
import sys
import yaml
from tutor.config.settings import PROJECT_ROOT
tiers = yaml.safe_load((PROJECT_ROOT / "config" / "model_router.yaml").read_text())["models"]["ollama"]
ids = {m.removeprefix("ollama:") for m in tiers[sys.argv[1]].values() if not m.startswith(("openai:", "bedrock:"))}
print(" ".join(sorted(ids)))
PY
)"
  log "Pulling the $tier-tier models: $models"
  for model in $models; do ollama pull "$model"; done
fi

# ------------------------------------------------------------------ 6. services
log "Installing systemd services"
install -m 644 "$APP_DIR/deploy/systemd/ai-tutor-web.service" /etc/systemd/system/
install -m 644 "$APP_DIR/deploy/systemd/ai-tutor-telegram.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable ai-tutor-web >/dev/null
systemctl restart ai-tutor-web
if grep -Eq '^TELEGRAM_BOT_TOKEN=[^[:space:]#]+' "$ENV_FILE"; then
  systemctl enable ai-tutor-telegram >/dev/null
  systemctl restart ai-tutor-telegram
  telegram="running"
else
  systemctl disable --now ai-tutor-telegram >/dev/null 2>&1 || true
  telegram="off (set TELEGRAM_BOT_TOKEN in $ENV_FILE, then re-run this script)"
fi

log "Waiting for the web app"
for _ in $(seq 1 60); do
  curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS http://127.0.0.1:8000/api/health >/dev/null || die "web app not healthy (journalctl -u ai-tutor-web -n 50)"

cat <<EOF

Done.
  Web app:   running on 127.0.0.1:8000 (open an SSH tunnel: see deploy/README.md)
  Telegram:  $telegram
  Logs:      journalctl -u ai-tutor-web -f      journalctl -u ai-tutor-telegram -f
  Smoke test (one teach + grade turn on a throwaway database):
             sudo -u $APP_USER -H $APP_DIR/.venv/bin/python $APP_DIR/scripts/smoke_turn.py --timeout 900
EOF
