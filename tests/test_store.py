from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from slipstream import paths
from slipstream.aero.runner import AeroResult
from slipstream.race.car import CarDesign
from slipstream.race.season import new_season
from slipstream.race.state import Budget, GameState
from slipstream.race.track import generate
from slipstream.shapes import library
from slipstream.store import db
from slipstream.store.migrations import CURRENT, SaveError, migrate

NUMBER = st.floats(0, 1e7, allow_nan=False)
V1 = st.fixed_dictionaries({
    "version": st.just(1),
    "team_name": st.text(max_size=20),
    "cash": NUMBER,
    "car": st.lists(st.floats(0, 24), min_size=7, max_size=7),
    "stars": st.dictionaries(st.text(min_size=1, max_size=10), st.integers(0, 3), max_size=5),
})  # fmt: skip


@given(V1)
def test_old_saves_survive_the_trip_up_and_back(doc: dict) -> None:
    before = repr(doc)
    assert migrate(migrate(doc, CURRENT), 1) == doc
    assert migrate(migrate(doc, 2), 1) == doc
    assert repr(doc) == before  # the original is never changed


@given(V1)
def test_migrated_saves_load(doc: dict) -> None:
    state = GameState.from_doc(doc)
    assert state.team == doc["team_name"] and state.budget.money == doc["cash"]
    assert state.budget.hours == 40 and state.stars == sum(doc["stars"].values())
    assert GameState.from_doc(state.to_doc()) == state


@given(
    money=NUMBER, hours=st.floats(0, 500), wing=st.floats(0, 24), step=st.integers(0, 20),
    upgrades=st.dictionaries(st.sampled_from(["light", "engine", "tyres"]), st.integers(0, 5)),
)  # fmt: skip
def test_current_saves_round_trip(
    money: float, hours: float, wing: float, step: int, upgrades: dict[str, int]
) -> None:
    state = GameState(
        "Team ü", Budget(money, hours), CarDesign(rear_wing=wing).clamped(), upgrades,
        {"first-breath": {"stars": 2, "best": 0.9}}, new_season(4), step,
    )  # fmt: skip
    assert GameState.from_doc(state.to_doc()) == state
    assert migrate(state.to_doc()) == state.to_doc()


@pytest.mark.parametrize(
    "bad",
    [{}, {"version": 0}, {"version": "3"}, {"version": True}, {"version": 99}, {"version": 1},
     {"version": 2, "design": 5}, {"version": 3},
     {"version": 1, "car": [1], "stars": {}, "team_name": "", "cash": 0}],
)  # fmt: skip
def test_damaged_saves_say_so(bad: dict) -> None:
    with pytest.raises(SaveError):
        GameState.from_doc(bad)


def test_negative_money_in_a_save_is_refused() -> None:
    doc = GameState().to_doc() | {"money": -5}
    with pytest.raises(SaveError):
        GameState.from_doc(doc)


def test_no_migration_to_unknown_versions() -> None:
    with pytest.raises(SaveError):
        migrate(GameState().to_doc(), 9)


@pytest.fixture
def store(home: Path) -> db.Store:
    return db.Store()


def test_everything_lives_in_the_home_folder(store: db.Store, home: Path) -> None:
    assert store.path == home / "slipstream.db" and store.path.exists()
    for folder in (paths.exports(), paths.tracks(), paths.shapes(), paths.cache()):
        assert folder.parent == home and folder.is_dir()


def test_default_home_is_dot_slipstream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SLIPSTREAM_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert paths.home() == tmp_path / ".slipstream"


def test_save_slots(store: db.Store) -> None:
    assert store.load_game(1) is None
    a, b = GameState(team="A"), GameState(team="B")
    store.save_game(1, "first", a.to_doc())
    store.save_game(2, "second", b.to_doc())
    store.save_game(1, "again", a.to_doc())
    assert [(s.slot, s.title) for s in store.slots()] == [(1, "again"), (2, "second")]
    assert GameState.from_doc(store.load_game(2) or {}).team == "B"
    store.delete_game(1)
    assert store.load_game(1) is None


def test_old_save_in_the_database_is_upgraded(store: db.Store) -> None:
    old = {
        "version": 1,
        "team_name": "Old",
        "cash": 5.0,
        "car": [1, 1, 0.05, 1, 0.2, 1, 1],
        "stars": {},
    }
    store.save_game(3, "old", old)
    loaded = store.load_game(3)
    assert loaded is not None and loaded["version"] == CURRENT


def test_corrupt_json_is_reported(store: db.Store) -> None:
    store.save_game(1, "x", {"version": 3})
    store._write("UPDATE saves SET payload = ?", ("{not json",))
    with pytest.raises(SaveError, match="damaged"):
        store.load_game(1)
    store._write("UPDATE saves SET payload = ?", ("[1]",))
    with pytest.raises(SaveError, match="damaged"):
        store.load_game(1)


def test_shape_library_with_tags(store: db.Store) -> None:
    from dataclasses import replace

    store.save_shape(replace(library.hatchback(), tags=("road", "blunt")))
    store.save_shape(library.airfoil("2412"))
    assert len(store.shapes()) == 2
    assert [s.name for s in store.shapes("ROAD")] == ["Pebble hatchback"]
    assert [s.name for s in store.shapes("naca")] == ["NACA 2412"]
    assert store.shape("NACA 2412") == library.airfoil("2412")
    assert store.shape("nope") is None
    assert store.delete_shape("NACA 2412") and not store.delete_shape("NACA 2412")
    with pytest.raises(ValueError):
        store.save_shape(replace(library.brick(), name="  "))


def test_awkward_names_are_safe(store: db.Store) -> None:
    from dataclasses import replace

    name = "Robert'); DROP TABLE shapes;--"
    store.save_shape(replace(library.brick(), name=name))
    assert store.shapes()[0].name == name


def result(drag: float) -> AeroResult:
    return AeroResult(drag, 0.1, drag, 0, 0, 0, 0.5, 0.1, 0, 10, {"body": (drag, 0.1)})


def test_run_cache(store: db.Store) -> None:
    assert store.cached_run("k") is None
    store.save_run("k", "wing", {"angle": 3}, result(0.2))
    assert store.cached_run("k") == result(0.2)
    store.save_run("j", "car", {}, result(0.3))
    assert [r.subject for r in store.runs()] == ["wing", "car"]
    assert store.runs("wing")[0].setup == {"angle": 3}


def test_tracks_and_settings(store: db.Store) -> None:
    t = generate(6)
    store.save_track(t)
    assert store.tracks() == [t]
    assert store.delete_track(t.name) and store.tracks() == []
    assert store.setting("theme", "dark") == "dark"
    store.set_setting("theme", "light")
    assert db.Store(store.path).setting("theme") == "light"


def test_daily_keeps_the_best(store: db.Store) -> None:
    assert store.record_daily("2031-01-01", 90.0, 1, {})
    assert not store.record_daily("2031-01-01", 91.0, 1, {})
    assert store.record_daily("2031-01-01", 88.0, 2, {})
    assert store.daily_best("2031-01-01") == (88.0, 2)
    assert store.daily_history() == [("2031-01-01", 88.0, 2)]


@pytest.mark.parametrize("version", [0, 1, 2, 3])
def test_database_upgrades_from_any_version(home: Path, version: int) -> None:
    path = paths.home() / "old.db"
    raw = sqlite3.connect(path)
    for script in db._SCHEMA[:version]:
        raw.executescript(script)
    raw.execute(f"PRAGMA user_version = {version}")
    if version:
        raw.execute("INSERT INTO settings VALUES ('a', 'kept')")
    raw.commit()
    raw.close()
    store = db.Store(path)
    assert store.setting("a", "none") == ("kept" if version else "none")
    store.save_run("k", "s", {}, result(1))
    store.record_daily("d", 1, 1, {})


def test_newer_database_is_refused(home: Path) -> None:
    path = paths.home() / "new.db"
    raw = sqlite3.connect(path)
    raw.execute("PRAGMA user_version = 99")
    raw.close()
    with pytest.raises(SaveError, match="newer"):
        db.Store(path)
