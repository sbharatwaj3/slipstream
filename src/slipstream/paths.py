"""Where Slipstream keeps its files.

Everything the player makes lives under ``~/.slipstream``. Set the
``SLIPSTREAM_HOME`` environment variable to use another folder (the tests do).
"""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """Return the Slipstream data folder, creating it on first use."""
    raw = os.environ.get("SLIPSTREAM_HOME")
    root = Path(raw).expanduser() if raw else Path.home() / ".slipstream"
    root.mkdir(parents=True, exist_ok=True)
    return root


def subdir(name: str) -> Path:
    """Return a folder inside the data folder, creating it on first use."""
    path = home() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def database() -> Path:
    return home() / "slipstream.db"


def exports() -> Path:
    return subdir("exports")


def tracks() -> Path:
    return subdir("tracks")


def shapes() -> Path:
    return subdir("shapes")


def cache() -> Path:
    return subdir("cache")
