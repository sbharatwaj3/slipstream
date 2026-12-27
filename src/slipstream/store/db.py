"""One small SQLite file holds saves, shapes, tunnel runs, tracks and settings."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slipstream import paths
from slipstream.aero.runner import AeroResult
from slipstream.race.track import Track
from slipstream.shapes.shape import Shape
from slipstream.store.migrations import SaveError, migrate

AUTOSAVE = 0
SLOTS = (1, 2, 3, 4, 5)

# Each entry upgrades the database by one version. Never edit an old one; add a new one.
_SCHEMA = (
    """
    CREATE TABLE saves (slot INTEGER PRIMARY KEY, title TEXT NOT NULL, payload TEXT NOT NULL,
                        updated TEXT NOT NULL);
    CREATE TABLE shapes (name TEXT PRIMARY KEY, payload TEXT NOT NULL, updated TEXT NOT NULL);
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """,
    """
    CREATE TABLE runs (key TEXT PRIMARY KEY, subject TEXT NOT NULL, setup TEXT NOT NULL,
                       result TEXT NOT NULL, created TEXT NOT NULL);
    CREATE INDEX runs_subject ON runs (subject);
    CREATE TABLE tracks (name TEXT PRIMARY KEY, payload TEXT NOT NULL);
    """,
    """
    CREATE TABLE daily (day TEXT PRIMARY KEY, score REAL NOT NULL, stars INTEGER NOT NULL,
                        payload TEXT NOT NULL);
    """,
)


@dataclass(frozen=True)
class SlotInfo:
    slot: int
    title: str
    updated: str


@dataclass(frozen=True)
class RunRecord:
    key: str
    subject: str
    setup: dict[str, Any]
    result: AeroResult
    created: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """All reading and writing goes through here. Safe to use from worker threads."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or paths.database()
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._upgrade()

    def _upgrade(self) -> None:
        version = int(self._db.execute("PRAGMA user_version").fetchone()[0])
        if version > len(_SCHEMA):
            self._db.close()
            raise SaveError("the save folder is from a newer Slipstream; please update")
        for number, script in enumerate(_SCHEMA[version:], version + 1):
            self._db.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _write(self, sql: str, values: tuple[Any, ...]) -> int:
        with self._lock, self._db:
            return self._db.execute(sql, values).rowcount

    def _read(self, sql: str, values: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    # ---- game saves ---------------------------------------------------------

    def save_game(self, slot: int, title: str, doc: dict[str, Any]) -> None:
        self._write(
            "INSERT OR REPLACE INTO saves VALUES (?, ?, ?, ?)",
            (slot, title, json.dumps(doc, allow_nan=False), _now()),
        )

    def load_game(self, slot: int) -> dict[str, Any] | None:
        """The save in this slot, brought up to date, or None if the slot is empty."""
        rows = self._read("SELECT payload FROM saves WHERE slot = ?", (slot,))
        if not rows:
            return None
        try:
            doc = json.loads(rows[0][0])
        except json.JSONDecodeError:
            raise SaveError("this save is damaged and cannot be read") from None
        if not isinstance(doc, dict):
            raise SaveError("this save is damaged and cannot be read")
        return migrate(doc)

    def slots(self) -> list[SlotInfo]:
        return [
            SlotInfo(*r) for r in self._read("SELECT slot, title, updated FROM saves ORDER BY slot")
        ]

    def delete_game(self, slot: int) -> None:
        self._write("DELETE FROM saves WHERE slot = ?", (slot,))

    # ---- shapes -------------------------------------------------------------

    def save_shape(self, shape: Shape) -> None:
        if not shape.name.strip():
            raise ValueError("give the shape a name first")
        self._write(
            "INSERT OR REPLACE INTO shapes VALUES (?, ?, ?)",
            (shape.name, json.dumps(shape.to_dict()), _now()),
        )

    def shapes(self, search: str = "") -> list[Shape]:
        """Saved shapes whose name or tags contain the search text."""
        rows = self._read("SELECT payload FROM shapes ORDER BY name COLLATE NOCASE")
        found = [Shape.from_dict(json.loads(r[0])) for r in rows]
        text = search.strip().lower()
        return [s for s in found if text in " ".join((s.name, *s.tags)).lower()]

    def shape(self, name: str) -> Shape | None:
        rows = self._read("SELECT payload FROM shapes WHERE name = ?", (name,))
        return Shape.from_dict(json.loads(rows[0][0])) if rows else None

    def delete_shape(self, name: str) -> bool:
        return self._write("DELETE FROM shapes WHERE name = ?", (name,)) > 0

    # ---- tunnel runs --------------------------------------------------------

    def cached_run(self, key: str) -> AeroResult | None:
        rows = self._read("SELECT result FROM runs WHERE key = ?", (key,))
        return AeroResult.from_dict(json.loads(rows[0][0])) if rows else None

    def save_run(self, key: str, subject: str, setup: dict[str, Any], result: AeroResult) -> None:
        self._write(
            "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)",
            (key, subject, json.dumps(setup), json.dumps(result.to_dict()), _now()),
        )

    def runs(self, subject: str | None = None) -> list[RunRecord]:
        sql = "SELECT key, subject, setup, result, created FROM runs"
        rows = (
            self._read(sql + " ORDER BY rowid")
            if subject is None
            else self._read(sql + " WHERE subject = ? ORDER BY rowid", (subject,))
        )
        return [
            RunRecord(k, s, json.loads(c), AeroResult.from_dict(json.loads(r)), t)
            for k, s, c, r, t in rows
        ]

    # ---- tracks -------------------------------------------------------------

    def save_track(self, track: Track) -> None:
        self._write(
            "INSERT OR REPLACE INTO tracks VALUES (?, ?)", (track.name, json.dumps(track.to_dict()))
        )

    def tracks(self) -> list[Track]:
        rows = self._read("SELECT payload FROM tracks ORDER BY name")
        return [Track.from_dict(json.loads(r[0])) for r in rows]

    def delete_track(self, name: str) -> bool:
        return self._write("DELETE FROM tracks WHERE name = ?", (name,)) > 0

    # ---- settings and daily scores ------------------------------------------

    def setting(self, key: str, default: str = "") -> str:
        rows = self._read("SELECT value FROM settings WHERE key = ?", (key,))
        return str(rows[0][0]) if rows else default

    def set_setting(self, key: str, value: str) -> None:
        self._write("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))

    def daily_best(self, day: str) -> tuple[float, int] | None:
        rows = self._read("SELECT score, stars FROM daily WHERE day = ?", (day,))
        return (float(rows[0][0]), int(rows[0][1])) if rows else None

    def record_daily(self, day: str, score: float, stars: int, payload: dict[str, Any]) -> bool:
        """Keep the best (lowest) score for the day. True if this one is a new best."""
        best = self.daily_best(day)
        if best is not None and best[0] <= score:
            return False
        self._write(
            "INSERT OR REPLACE INTO daily VALUES (?, ?, ?, ?)",
            (day, score, stars, json.dumps(payload)),
        )
        return True

    def daily_history(self) -> list[tuple[str, float, int]]:
        return [
            (str(a), float(b), int(c))
            for a, b, c in self._read("SELECT day, score, stars FROM daily ORDER BY day DESC")
        ]
