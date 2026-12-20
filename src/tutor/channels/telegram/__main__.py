"""Run the Telegram bot as its own process: ``python -m tutor.channels.telegram`` (Ctrl+C to stop).

A configuration problem (no token, bad allowlist) exits with 78 (EX_CONFIG), which the systemd unit
lists in RestartPreventExitStatus, so a bot without a token stays stopped instead of restart-looping.
"""

import asyncio
import contextlib
import logging
import sys

from tutor.app import run_telegram

EX_CONFIG = 78

if __name__ == "__main__":
    try:
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(run_telegram())
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            sys.exit(EX_CONFIG)
        raise
    except ValueError as exc:  # e.g. TELEGRAM_ALLOWED_USER_IDS is not a list of numbers
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    except Exception:  # through the redacting log formatter: a raw traceback could show the token
        logging.getLogger("tutor.channels.telegram").exception("the Telegram bot stopped unexpectedly")
        sys.exit(1)
