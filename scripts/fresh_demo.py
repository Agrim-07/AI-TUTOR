"""Create a fresh, empty demo database for screen recording (and optionally start the web app on it).

Old test history never appears on screen: the demo gets its own database and upload folder under
data/demo/<name>/. Nothing existing is deleted or changed; data/tutor.db stays as it is. Everything
under data/ is gitignored and private to this machine.

Usage (from the project folder):
    .venv/Scripts/python.exe scripts/fresh_demo.py                  # create data/demo/demo-<time>/, print how to use it
    .venv/Scripts/python.exe scripts/fresh_demo.py --run            # create it and start the web app on it
    .venv/Scripts/python.exe scripts/fresh_demo.py --run --tier small
    .venv/Scripts/python.exe scripts/fresh_demo.py --run --name take2

The browser keeps a random device id in localStorage. In a fresh database that id is an unknown user, so
the tutor starts at onboarding with no history. Use a private window if you also want a new device id.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "data" / "demo"
NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def create(name: str) -> Path:
    """Create data/demo/<name>/ with a migrated, empty database. Refuses to reuse an existing folder."""
    from tutor.repositories.sqlite.database import SQLiteDatabase

    folder = DEMO_ROOT / name
    if folder.exists():
        raise SystemExit(f"{folder} already exists; pick another --name (nothing was changed)")
    (folder / "uploads").mkdir(parents=True)
    SQLiteDatabase(folder / "tutor.db")  # applies every migration to the new, empty file
    return folder


def demo_env(folder: Path, tier: str | None) -> dict[str, str]:
    """Environment overrides that point the app at the demo folder (pydantic-settings reads these)."""
    env = {"SQLITE_PATH": str(folder / "tutor.db"), "DATA_DIR": str(folder)}
    if tier:
        env["MODEL_TIER"] = tier
    return env


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, create the demo folder, and optionally run the web app on it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default=datetime.now().strftime("demo-%Y%m%d-%H%M%S"))
    parser.add_argument("--run", action="store_true", help="start the web app on the new database")
    parser.add_argument("--tier", choices=["small", "default"], help="model tier for --run (default: from .env)")
    args = parser.parse_args(argv)
    if not NAME.match(args.name):
        raise SystemExit("--name may use letters, digits, '-' and '_' only (max 40)")

    folder = create(args.name)
    env = demo_env(folder, args.tier)
    print(f"Fresh demo database: {folder / 'tutor.db'}")
    if not args.run:
        print("Start the app on it with:")
        print("  " + " ".join(f"$env:{k}='{v}';" for k, v in env.items()) + r" .venv\Scripts\python.exe -m tutor.app")
        return

    os.environ.update(env)
    from tutor.app import main as run_app

    print("Starting the web app on the demo database (Ctrl+C to stop)...")
    run_app()


if __name__ == "__main__":
    sys.exit(main())
