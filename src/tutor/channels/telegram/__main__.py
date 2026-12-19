"""Run the Telegram bot as its own process: ``python -m tutor.channels.telegram`` (Ctrl+C to stop)."""

import asyncio
import contextlib

from tutor.app import run_telegram

if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_telegram())
