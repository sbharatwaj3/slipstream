"""Keep tests away from the real ~/.slipstream, and make them repeatable."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_SHARED = Path(tempfile.gettempdir()) / "slipstream-test-cache"
_SHARED.mkdir(exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_SHARED))
os.environ["SLIPSTREAM_HOME"] = tempfile.mkdtemp(prefix="slipstream-test-")
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import pytest  # noqa: E402
from hypothesis import HealthCheck, settings  # noqa: E402

settings.register_profile(
    "slipstream",
    deadline=None,
    max_examples=40,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
settings.load_profile("slipstream")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh, empty data folder for one test."""
    folder = tmp_path / "home"
    monkeypatch.setenv("SLIPSTREAM_HOME", str(folder))
    return folder
