"""Driving the real app with a pretend keyboard and mouse."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from textual.pilot import Pilot
from textual.widgets import DataTable, Input, OptionList, Static

from slipstream import paths
from slipstream.aero import lab as lab_module
from slipstream.race.campaign import BY_ID
from slipstream.race.car import CarDesign
from slipstream.race.state import GameState
from slipstream.shapes import library
from slipstream.store.db import Store
from slipstream.ui import widgets
from slipstream.ui.app import THEMES, SlipstreamApp
from slipstream.ui.base import SlipScreen
from slipstream.ui.screens import design
from slipstream.ui.screens.home import HomeScreen
from slipstream.ui.screens.racing import GarageScreen
from slipstream.ui.screens.tunnel import STEPS, ReportScreen, TunnelScreen
from slipstream.ui.widgets import Ask, Banner, HelpBox, KeyBar, Pick
from tests.test_optimize import Inline, fake_result

pytestmark = pytest.mark.usefixtures("home")
PLACES = list(SlipstreamApp.PLACES)


@asynccontextmanager
async def running(
    place: str | None = None, size: tuple[int, int] = (120, 40)
) -> AsyncIterator[tuple[SlipstreamApp, Pilot[None]]]:
    app = SlipstreamApp(warm=False)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        if place:
            app.go(place)
            await pilot.pause()
        yield app, pilot


async def until(pilot: Pilot[None], check: Callable[[], bool], seconds: float = 40) -> None:
    """Wait for background work, failing loudly if it never finishes."""
    for _ in range(int(seconds / 0.05)):
        if check():
            return
        await pilot.pause(0.05)
    raise AssertionError("timed out")


def text_of(app: SlipstreamApp, selector: str) -> str:
    return str(app.screen.query_one(selector, Static).render())


@pytest.fixture
def quick_runs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replace slow tunnel runs with instant pretend ones (small real flow pictures)."""
    from slipstream.aero.runner import run as real_run

    calls: list[Any] = []

    def pretend(parts: Any, setup: Any, *, progress: Any = None, **_: Any) -> Any:
        calls.append(setup)
        if progress:
            progress(0.5)
            progress(1.0)
        small = {"nx": 80, "ny": 40, "reynolds": 300.0}
        result, picture = real_run(parts, replace(setup, **small), settle=50, steps=50)
        numbers = {"drag": 0.1 + abs(setup.angle) / 100, "lift": setup.angle / 12}
        return replace(result, **numbers), picture

    monkeypatch.setattr(lab_module.runner, "run", pretend)
    return calls


# ---- the clarity rule: every screen explains itself ----


@pytest.mark.parametrize("place", ["home", *PLACES])
async def test_every_screen_has_a_header_keys_and_help(place: str) -> None:
    async with running(None if place == "home" else place) as (app, pilot):
        screen = app.screen
        assert isinstance(screen, SlipScreen)
        banner = screen.query_one(Banner)
        assert screen.NAME in str(banner.render())
        assert len(banner.what) > 25 and banner.what.rstrip().endswith((".", "!", "?"))
        hints = " ".join(screen.query_one(KeyBar).lines)
        for b in screen.all_keys():
            if b.show:
                assert b.description in hints, b
        assert "? Help" in hints and "Esc Back" in hints
        await pilot.press("question_mark")
        assert isinstance(app.screen, HelpBox)
        words = app.screen.text()
        assert screen.NAME in words and len(screen.GUIDE) > 150
        await pilot.press("escape")
        assert app.screen is screen


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("size", [(80, 24), (200, 60)])
async def test_every_screen_fits_small_and_large_windows(place: str, size: tuple[int, int]) -> None:
    async with running(place, size) as (app, pilot):
        await pilot.pause(0.1)
        bar = app.screen.query_one(KeyBar)
        assert len(bar.lines) == bar.size.height  # no hint is cut off
        assert all(len(line) <= size[0] for line in bar.lines)
        await pilot.press("escape")
        assert isinstance(app.screen, HomeScreen)


def test_every_key_has_an_action_behind_it() -> None:
    screens = [p.make for p in SlipstreamApp.PLACES.values()] + [ReportScreen, HomeScreen]
    for cls in screens:
        for b in cls.all_keys():  # type: ignore[attr-defined]
            name = b.action.split("(")[0]
            if "." not in name:
                assert hasattr(cls, f"action_{name}"), (cls, b)


async def test_menu_opens_with_the_keyboard() -> None:
    async with running() as (app, pilot):
        assert app.screen.query_one(OptionList).option_count == len(PLACES) == 16
        await pilot.press("down", "enter")
        assert isinstance(app.screen, TunnelScreen)
        await pilot.press("escape", "escape")
        assert isinstance(app.screen, HomeScreen)


async def test_command_palette_lists_every_place_and_action() -> None:
    async with running("tunnel") as (app, _):
        titles = [c.title for c in app.get_system_commands(app.screen)]
        for place in SlipstreamApp.PLACES.values():
            assert f"Go to {place.label}" in titles
        assert "Wind tunnel: Pause" in titles and "Colours: meadow" in titles


async def test_command_palette_jumps() -> None:
    async with running("tunnel") as (app, pilot):
        await pilot.press("ctrl+p")
        await pilot.press(*"Go to Garage")
        await until(pilot, lambda: bool(app.screen.query("OptionList")))
        await pilot.pause(0.5)
        await pilot.press("down", "enter")
        await until(pilot, lambda: isinstance(app.screen, GarageScreen))


async def test_keys_can_be_clicked() -> None:
    async with running("tunnel") as (app, pilot):
        bar = app.screen.query_one(KeyBar)
        row = next(k for k, line in enumerate(bar.lines) if "Pause" in line)
        await pilot.click(KeyBar, offset=(bar.lines[row].index("Pause") + 2, row))
        assert app.screen.live.paused  # type: ignore[attr-defined]


# ---- tunnel ----


async def test_tunnel_runs_pauses_and_steps() -> None:
    async with running("tunnel") as (app, pilot):
        screen = app.screen
        assert isinstance(screen, TunnelScreen)
        await until(pilot, lambda: screen.live.tunnel is not None and screen.live.tunnel.steps > 30)
        await pilot.press("space")
        tunnel = screen.live.tunnel
        assert tunnel is not None
        before = tunnel.steps
        await pilot.pause(0.2)
        assert tunnel.steps == before
        await pilot.press("full_stop")
        assert tunnel.steps == before + 20


async def test_tunnel_controls() -> None:
    async with running("tunnel") as (app, pilot):
        screen = app.screen
        assert isinstance(screen, TunnelScreen)
        await pilot.press("space")
        seen = {screen.live.view_mode}
        for _ in range(4):
            await pilot.press("v")
            seen.add(screen.live.view_mode)
        assert len(seen) == 5
        await pilot.press("right", "right", "left")
        assert screen.live.setup.angle == 1
        high = screen.live.setup.ride_height
        await pilot.press("up")
        assert screen.live.setup.ride_height > high
        await pilot.press("right_square_bracket")
        assert screen.live.setup.reynolds > 5000
        await pilot.press("m")
        assert screen.live.setup.model == "bgk"
        await pilot.press("g")
        assert screen.live.setup.ground == "none"
        await pilot.press("plus")
        assert screen.live.zoom.zoom > 1
        await pilot.press("minus", "minus")
        assert screen.live.zoom.zoom == 1
        await pilot.press("p")
        assert app.palette == "ember" == Store(app.store.path).setting("palette")
        await pilot.press("c")
        assert "race car" in text_of(app, "#settings")
        await pilot.press("r")
        assert screen.live.tunnel is not None and screen.live.tunnel.steps == 0


async def test_clicking_the_air_reads_it() -> None:
    async with running("tunnel") as (app, pilot):
        await pilot.press("space")
        await pilot.click("#live", offset=(5, 3))
        assert "Air here moves at" in text_of(app, "#status")


async def test_tunnel_exports_and_report(quick_runs: list[Any]) -> None:
    async with running("tunnel") as (app, pilot):
        await pilot.press("full_stop", "e", "d")
        kinds = {p.suffix for p in paths.exports().iterdir()}
        assert kinds == {".png", ".csv"}
        await pilot.press("w")
        await until(pilot, lambda: isinstance(app.screen, ReportScreen))
        assert "Where the drag comes from" in text_of(app, "#report")
        await pilot.press("h", "e")
        assert any(p.suffix == ".html" for p in paths.exports().iterdir())


async def test_unstable_air_restarts_calmer() -> None:
    async with running("tunnel") as (app, pilot):
        live = app.screen.live  # type: ignore[attr-defined]
        await pilot.press("space")
        live.tunnel._f[1] = np.nan
        await pilot.press("full_stop")
        await pilot.pause()
        assert live.setup.reynolds == 2500
        assert np.isfinite(live.tunnel.state()).all()


async def test_shape_picker_changes_the_shape() -> None:
    async with running("tunnel") as (app, pilot):
        await pilot.press("s")
        assert isinstance(app.screen, Pick)
        await pilot.press("down", "enter")
        assert app.shape.name == "Brick"
        assert "Brick" in text_of(app, "#settings")


# ---- tutorial ----


async def test_tutorial_walks_through_every_step_and_remembers() -> None:
    async with running("tutorial") as (app, pilot):
        for k in range(len(STEPS)):
            assert f"{k + 1} of {len(STEPS)}" in text_of(app, "#lesson")
            await pilot.press("n")
        await pilot.press("b")
        assert app.state.tutorial_step == len(STEPS) - 2
    async with running("tutorial") as (app, _):
        assert f"{len(STEPS) - 1} of" in text_of(app, "#lesson")


def test_tutorial_covers_the_big_ideas() -> None:
    words = " ".join(text for _, text, *_ in STEPS)
    for idea in ("Red means fast air", "swirls behind the pole are drag", "STALL", "DOWNFORCE"):
        assert idea in words


# ---- designer ----


async def test_designer_keyboard_editing_and_undo() -> None:
    async with running("designer") as (app, pilot):
        start = app.shape
        await pilot.press("tab", "tab", "up", "up")
        assert app.shape.points[2][1] == pytest.approx(start.points[2][1] + 0.01)
        await pilot.press("a")
        assert len(app.shape.points) == len(start.points) + 1
        await pilot.press("x", "u", "u", "u", "u")
        assert app.shape == start
        await pilot.press("o", "f", "w")
        assert not app.shape.smooth and app.shape.valid and app.shape.wheels


async def test_designer_mouse_drag() -> None:
    async with running("designer") as (app, pilot):
        screen = app.screen
        assert isinstance(screen, design.DesignerScreen)
        k = 4
        dot = screen.easel.dots(screen.shape.array[k : k + 1])[0]
        at = (int(dot[0] // 2), int(dot[1] // 4))
        before = screen.shape.points[k]
        await pilot.mouse_down("#canvas", offset=at)
        assert screen.dragging and screen.chosen == k
        await pilot.hover("#canvas", offset=(at[0], at[1] - 3))
        await pilot.mouse_up("#canvas", offset=(at[0], at[1] - 3))
        assert not screen.dragging
        assert app.shape.points[k][1] > before[1] + 0.02
        assert len(screen.history) == 1


async def type_in(app: SlipstreamApp, pilot: Pilot[None], text: str) -> None:
    app.screen.query_one(Input).value = text
    await pilot.press("enter")
    await pilot.pause()


async def test_designer_wing_code_import_and_save(tmp_path: Path) -> None:
    async with running("designer") as (app, pilot):
        await pilot.press("n")
        await type_in(app, pilot, "99")
        assert "4 digits" in text_of(app, "#error")
        await type_in(app, pilot, "4415")
        assert app.shape.name == "NACA 4415"
        file = tmp_path / "ramp.csv"
        file.write_text("0,0\n1,0\n1,0.4\n")
        await pilot.press("i")
        await type_in(app, pilot, str(tmp_path / "nope.csv"))
        assert "no file" in text_of(app, "#error")
        await type_in(app, pilot, str(file))
        assert app.shape.name == "ramp"
        await pilot.press("s")
        await type_in(app, pilot, "My [ramp]")
        await type_in(app, pilot, "Steep, odd, steep")
        saved = app.store.shape("My [ramp]")
        assert saved is not None and saved.tags == ("steep", "odd")
        await pilot.press("t")
        assert isinstance(app.screen, TunnelScreen)


# ---- sweep, library, optimizer, slices ----


async def test_sweep_screen(quick_runs: list[Any]) -> None:
    async with running("sweep") as (app, pilot):
        app.use_shape("NACA 0012")
        await pilot.press("a")
        await type_in(app, pilot, "5 1")
        assert "three numbers" in text_of(app, "#error")
        await type_in(app, pilot, "0 12 3")
        await pilot.press("enter")
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        await pilot.pause()
        assert [s.angle for s in quick_runs] == [0, 3, 6, 9, 12]
        assert "12" in text_of(app, "#table")
        await pilot.press("d")
        assert any(p.suffix == ".csv" for p in paths.exports().iterdir())


async def test_library_measure_tag_search_print_delete(quick_runs: list[Any]) -> None:
    async with running() as (app, pilot):
        for name in ("Brick", "Teardrop"):
            app.store.save_shape(library.builtin(name))
        app.go("library")
        await pilot.pause()
        table = app.screen.query_one(DataTable)
        assert table.row_count == 2
        await pilot.press("m")
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        await pilot.pause()
        assert "0.1" in str(table.get_row_at(0)[2])
        await pilot.press("w")
        assert "Brick" in text_of(app, "#facts")
        await pilot.press("t")
        await type_in(app, pilot, "blocky")
        await pilot.press("slash")
        await type_in(app, pilot, "blocky")
        assert table.row_count == 1
        await pilot.press("e")
        await type_in(app, pilot, "100 30")
        await pilot.press("d")
        assert {p.suffix for p in paths.exports().iterdir()} == {".stl", ".csv"}
        await pilot.press("enter")
        assert app.shape.name == "Brick"
        await pilot.press("delete", "enter")  # the first answer is "no"
        assert app.store.shape("Brick") is not None
        await pilot.press("delete", "down", "enter")
        assert app.store.shape("Brick") is None


async def test_optimizer_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(design, "make_pool", lambda: Inline(fake_result))
    async with running() as (app, pilot):
        app.use_shape("Teardrop")
        app.go("optimizer")
        await pilot.pause()
        await pilot.press("left", "left", "enter")
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        await pilot.pause()
        assert len(app.screen.attempts) == 33  # type: ignore[attr-defined]
        assert "Why" in text_of(app, "#why") and "33" in text_of(app, "#why")
        await pilot.press("k")
        assert app.store.shape("Teardrop (tuned)") is not None
        await pilot.press("c")
        await type_in(app, pilot, "0.2")
        assert "0.200" in text_of(app, "#facts")
        await pilot.press("g", "down", "enter")
        assert "Most downforce" in text_of(app, "#facts")


async def test_slices_screen(quick_runs: list[Any]) -> None:
    async with running("slices") as (app, pilot):
        await pilot.press("minus", "minus", "left", "up", "full_stop", "enter")
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        await pilot.pause()
        assert len(quick_runs) == 3
        assert "Lost round the tips" in text_of(app, "#result")


# ---- racing ----


async def test_garage_dials_lap_and_upgrades() -> None:
    async with running("garage") as (app, pilot):
        await pilot.press("down", "right", "right", "right")
        assert app.state.design.rear_wing == 13
        await pilot.press("enter")
        assert "Lap" in text_of(app, "#result")
        await pilot.press("right", "enter")
        assert "a lap" in text_of(app, "#result") or "unchanged" in text_of(app, "#result")
        cash = app.state.budget.money
        await pilot.press("u", "enter")
        assert app.state.budget.money < cash and app.state.upgrades == {"light": 1}
        await pilot.press("r")
        assert app.state.design == CarDesign()


async def test_tunnel_test_costs_once_then_is_free(quick_runs: list[Any]) -> None:
    async with running("garage") as (app, pilot):
        await pilot.press("t")
        assert app.state.budget.hours == 56 and app.state.budget.money == 985_000
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        await pilot.pause()
        assert "tested in the tunnel" in text_of(app, "#numbers")
        await pilot.press("t")
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        assert app.state.budget.hours == 56 and len(quick_runs) == 1
        app.state.budget.hours = 1
        await pilot.press("right", "t")
        assert app.state.budget.hours == 1 and len(quick_runs) == 1


async def test_playing_a_challenge() -> None:
    async with running("campaign") as (app, pilot):
        await pilot.press("down", "down", "enter")
        screen = app.screen
        assert isinstance(screen, GarageScreen) and screen.challenge is BY_ID["twisty-business"]
        await pilot.press("right")  # the front wing is locked here
        assert app.state.design == CarDesign()
        await pilot.press("down", *["right"] * 11, "enter")
        assert app.state.campaign["twisty-business"]["stars"] >= 2
        assert app.state.budget.money > 1_000_000
        rich = app.state.budget.money
        await pilot.press("enter")  # the same result again pays nothing
        assert app.state.budget.money == rich
        await pilot.press("escape")
        assert "★★" in str(app.screen.query_one(DataTable).get_row_at(2)[2])


async def test_season_race_and_strategy() -> None:
    async with running("season") as (app, pilot):
        await pilot.press("t", "down", "down", "enter", "enter")
        season = app.state.season
        assert season is not None and season["round"] == 1
        mine = next(f for f in season["results"][0]["finishes"] if f["you"])
        assert mine["stops"] == 1
        assert "You came P" in text_of(app, "#status")
        assert app.store.load_game(0) is not None  # autosaved
        await pilot.press("g")
        assert isinstance(app.screen, GarageScreen)
        await pilot.press("escape", "i", "escape", "n", "down", "enter")
        assert app.state.season is not None and app.state.season["round"] == 0


async def test_track_screen_grow_draw_save_open() -> None:
    async with running("tracks") as (app, pilot):
        screen: Any = app.screen
        first = screen.track
        await pilot.press("n", "enter")
        assert screen.track != first and "Lap" in text_of(app, "#facts")
        await pilot.press("up", "left", "d")
        for x, y in ((20, 5), (60, 4), (62, 18)):
            await pilot.click("#map", offset=(x, y))
        await pilot.press("enter")
        assert screen.drawing is not None  # three points are not enough
        await pilot.click("#map", offset=(22, 20))
        await pilot.press("enter")
        assert screen.drawing is None and screen.track.name == "My track"
        await pilot.press("s")
        await type_in(app, pilot, "Back garden")
        assert (paths.tracks() / "back-garden.json").exists()
        await pilot.press("u")
        assert app.track.name == "Back garden"
        (paths.tracks() / "broken.json").write_text("{")
        await pilot.press("n", "o", "enter")
        assert screen.track.name == "Back garden"


async def test_chase_screen() -> None:
    async with running("chase") as (app, pilot):
        chase = app.screen.chase  # type: ignore[attr-defined]
        await until(pilot, lambda: chase.time > 0.3)
        await pilot.press("t", "space")
        assert not chase.tucked and chase.boosting
        await pilot.press("p")
        now = chase.time
        await pilot.pause(0.2)
        assert chase.time == now
        await pilot.press("w")
        assert isinstance(app.screen, TunnelScreen)
        assert "Two cars" in text_of(app, "#settings")


async def test_daily_challenge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SlipstreamApp, "today", lambda self: date(2031, 7, 4))
    async with running("daily") as (app, pilot):
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]
        await pilot.pause()
        assert "04 July 2031" in text_of(app, "#today")
        await pilot.press("enter")
        assert isinstance(app.screen, GarageScreen)
        await pilot.press("enter")
        out = app.store.daily_best("2031-07-04")
        assert out is not None or "Not allowed" in text_of(app, "#result")
        assert app.state.campaign == {}


# ---- saves, settings, photo ----


async def test_save_load_and_new_team() -> None:
    async with running("saves") as (app, pilot):
        app.state.team = "Keepers"
        await pilot.press("down", "s")
        await pilot.press("n")
        await type_in(app, pilot, "")
        assert "letters" in text_of(app, "#error")
        await type_in(app, pilot, "Fresh Start")
        assert app.state.team == "Fresh Start"
        await pilot.press("enter")
        assert app.state.team == "Keepers"
        await pilot.press("delete", "down", "enter")
        assert app.store.load_game(1) is None


async def test_progress_survives_a_restart() -> None:
    async with running("garage") as (app, pilot):
        await pilot.press("u", "enter")
        spent = app.state.budget.money
    async with running() as (app, _):
        assert app.state.budget.money == spent and app.state.upgrades == {"light": 1}


async def test_damaged_autosave_does_not_stop_the_app() -> None:
    store = Store()
    store.save_game(0, "x", {"version": 3, "team": 5})
    store.close()
    async with running() as (app, _):
        assert app.state == GameState() and "Starting fresh" in app.start_note


@pytest.mark.parametrize("theme", [t.name for t in THEMES])
async def test_themes(theme: str) -> None:
    async with running("settings") as (app, pilot):
        app.set_theme(theme)
        await pilot.pause()
        assert app.theme == theme
    async with running() as (app, _):
        assert app.theme == theme


async def test_settings_colours() -> None:
    async with running("settings") as (app, pilot):
        await pilot.press("c", "down", "down", "enter")
        assert app.palette == "meadow" and "meadow" in text_of(app, "#facts")


async def test_photo_screen(tmp_path: Path) -> None:
    file = tmp_path / "smoke [1].png"
    Image.new("RGB", (64, 32), (200, 200, 200)).save(file)
    async with running("photo") as (app, pilot):
        await pilot.press("o")
        await type_in(app, pilot, str(tmp_path / "missing.png"))
        assert "picture" in text_of(app, "#error")
        await type_in(app, pilot, str(file))
        await pilot.pause()
        assert app.screen.query_one("#photo").display
        await pilot.press("f", "b", "right", "v")
        assert app.screen.live.setup.angle == 1  # type: ignore[attr-defined]


async def test_jobs_can_be_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    def slow(*_: Any, progress: Any = None, **__: Any) -> Any:
        while True:
            time.sleep(0.01)
            progress(0.1)

    monkeypatch.setattr(lab_module.runner, "run", slow)
    async with running("sweep") as (app, pilot):
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert app.screen.busy  # type: ignore[attr-defined]
        await pilot.press("x")
        await until(pilot, lambda: not app.screen.busy)  # type: ignore[attr-defined]


async def test_pop_ups_cancel() -> None:
    async with running() as (app, pilot):
        answers: list[Any] = []
        for box in (Ask("Q", "h"), Pick("P", [("a", "A")])):
            app.push_screen(box, answers.append)
            await pilot.pause()
            await pilot.press("escape")
        assert answers == [None, None]


def test_small_text_helpers() -> None:
    assert widgets.bar(5, 0, 10, 11) == "─────●─────"
    assert widgets.bar(99, 0, 10, 5) == "────●"
    assert widgets.stars(2) == "★★☆"
    assert widgets.key_name("left,right") == "←/→"
