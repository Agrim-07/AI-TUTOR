"""scripts/fresh_demo.py: a new empty database per demo; nothing existing is touched."""

import importlib.util
import sqlite3
from pathlib import Path

import pytest

from tutor.config.settings import Settings
from tutor.repositories.sqlite.migrations import MIGRATIONS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fresh_demo.py"


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fresh_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DEMO_ROOT", tmp_path / "demo")
    return module


def test_creates_an_empty_fully_migrated_database(fresh):
    folder = fresh.create("take1")
    conn = sqlite3.connect(folder / "tutor.db")
    assert conn.execute("select version from schema_version").fetchone()[0] == len(MIGRATIONS)
    assert conn.execute("select count(*) from profiles").fetchone()[0] == 0
    assert (folder / "uploads").is_dir()


def test_refuses_to_reuse_a_folder_and_rejects_odd_names(fresh):
    fresh.create("take1")
    with pytest.raises(SystemExit, match="already exists"):
        fresh.create("take1")
    with pytest.raises(SystemExit, match="letters, digits"):
        fresh.main(["--name", "../escape"])


def test_env_points_the_app_settings_at_the_demo_folder(fresh, monkeypatch):
    folder = fresh.create("take2")
    for key, value in fresh.demo_env(folder, "small").items():
        monkeypatch.setenv(key, value)
    settings = Settings(_env_file=None)
    assert settings.sqlite_path == folder / "tutor.db"
    assert settings.data_dir == folder
    assert settings.model_tier.value == "small"
