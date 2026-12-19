import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tutor.config.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, sqlite_path=tmp_path / "t.db", data_dir=tmp_path)
