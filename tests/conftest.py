import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_sample_runs import make_runs

from expagent import RunStore


@pytest.fixture
def store(tmp_path):
    make_runs(tmp_path / "runs")
    return RunStore(tmp_path / "runs")
