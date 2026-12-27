"""The app itself: shared state, menus, themes and the command palette."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable
from datetime import date
from typing import Any, ClassVar, NamedTuple

from textual.app import App, SystemCommand
from textual.binding import Binding
from textual.screen import Screen
from textual.theme import Theme

from slipstream import bench
from slipstream.aero.lab import Lab
from slipstream.aero.surrogate import default_surrogate
from slipstream.race.car import CarDesign, CarSpec
from slipstream.race.state import GameState
from slipstream.race.track import Track, generate
from slipstream.shapes import library
from slipstream.shapes.shape import Shape
from slipstream.store.db import AUTOSAVE, Store
from slipstream.store.migrations import SaveError
from slipstream.ui.base import SlipScreen
from slipstream.ui.screens.design import (
    DesignerScreen,
    LibraryScreen,
    OptimizeScreen,
    SlicesScreen,
    SweepScreen,
)
from slipstream.ui.screens.home import HomeScreen, PhotoScreen, SavesScreen, SettingsScreen
from slipstream.ui.screens.racing import (
    CampaignScreen,
    ChaseScreen,
    DailyScreen,
    GarageScreen,
    SeasonScreen,
    TrackScreen,
)
from slipstream.ui.screens.tunnel import TunnelScreen, TutorialScreen
from slipstream.viz import colormaps

THEMES = (
    Theme(
        "slipstream", primary="#2f6fde", secondary="#5abeff", accent="#ffb02e",
        background="#0a0d14", surface="#121722", panel="#1b2230", foreground="#e6e9f0",
        success="#4ccf8a", warning="#f0762b", error="#ff5a5a", dark=True,
    ),
    Theme(
        "drawing-office", primary="#1f5fbf", secondary="#2a7f9e", accent="#a34700",
        background="#f4f1ea", surface="#fffdf8", panel="#e4dfd3", foreground="#22252b",
        success="#1d7a46", warning="#a35a00", error="#b3261e", dark=False,
    ),
    Theme(
        "high-contrast", primary="#ffffff", secondary="#ffff00", accent="#ffff00",
        background="#000000", surface="#000000", panel="#2a2a2a", foreground="#ffffff",
        success="#00ff88", warning="#ffaa00", error="#ff6666", dark=True,
    ),
)  # fmt: skip


class Place(NamedTuple):
    """A menu entry."""

    label: str
    hint: str
    make: Callable[[], SlipScreen]


class SlipstreamApp(App[None]):
    """Wind tunnel, design office and race team in one terminal window."""

    TITLE = "Slipstream"
    COMMAND_PALETTE_BINDING = "ctrl+p"
    BINDINGS = [Binding("ctrl+q", "quit", "Quit", show=False)]
    PLACES: ClassVar[dict[str, Place]] = {
        "tutorial": Place("Tutorial", "Start here: nine short lessons", TutorialScreen),
        "tunnel": Place("Wind tunnel", "Watch air flow round your shape, live", TunnelScreen),
        "designer": Place("Shape designer", "Draw or import a shape", DesignerScreen),
        "sweep": Place("Angle sweep", "Try many angles, find stall", SweepScreen),
        "optimizer": Place("Shape optimizer", "Let the computer improve it", OptimizeScreen),
        "library": Place("Design library", "Saved shapes, best trade-offs, STL", LibraryScreen),
        "slices": Place("3D slices", "A simple 3D wing from 2D cuts", SlicesScreen),
        "photo": Place("Smoke photo", "Compare with a real smoke photo", PhotoScreen),
        "garage": Place("Garage", "Build your race car with seven dials", GarageScreen),
        "tracks": Place("Tracks", "Grow or draw a track, run a lap", TrackScreen),
        "campaign": Place("Campaign", "Twelve challenges with stars", CampaignScreen),
        "season": Place("Season", "Eight races against six rivals", SeasonScreen),
        "chase": Place("Slipstream chase", "Catch the tow and pass", ChaseScreen),
        "daily": Place("Daily challenge", "A new one every day", DailyScreen),
        "saves": Place("Saves", "Load, save or start a new team", SavesScreen),
        "settings": Place("Settings", "Themes, colours, speed test", SettingsScreen),
    }

    def __init__(self, *, warm: bool = True) -> None:
        super().__init__()
        for theme in THEMES:
            self.register_theme(theme)
        self.store = Store()
        self.lab = Lab(self.store)
        self.state = GameState()
        self.shape: Shape = library.hatchback()
        self.track: Track = generate(3, twist=0.5)
        self.ready = not warm
        self.palette = self.store.setting("palette", "rainbow")
        if self.palette not in colormaps.NAMES:
            self.palette = "rainbow"
        saved = self.store.setting("theme", "slipstream")
        self.theme = saved if saved in self.available_themes else "slipstream"
        self.start_note = ""
        try:
            doc = self.store.load_game(AUTOSAVE)
            if doc is not None:
                self.state = GameState.from_doc(doc)
        except SaveError as exc:
            self.start_note = f"The autosave could not be read ({exc}). Starting fresh."
        last = self.store.shape(self.store.setting("shape"))
        if last is not None and last.valid:
            self.shape = last

    def on_mount(self) -> None:
        self.push_screen(HomeScreen())
        if self.start_note:
            self.notify(self.start_note, severity="warning", timeout=10, markup=False)
        if not self.ready:
            self.run_worker(self._warm_up, thread=True, group="warm")

    def on_unmount(self) -> None:
        self.store.set_setting("theme", self.theme)
        self.store.close()

    def _warm_up(self) -> None:
        bench.warm_up()
        with contextlib.suppress(RuntimeError):  # the app may already be closing
            self.call_from_thread(self._warmed)

    def _warmed(self) -> None:
        self.ready = True
        for screen in self.screen_stack:
            if isinstance(screen, HomeScreen):
                screen.refresh_team()

    # ---- getting about ----------------------------------------------------------

    def go(self, key: str) -> None:
        """Open a place from the menu."""
        if not self.ready:
            self.notify("Still getting the solver ready. A few seconds, first launch only.")
            return
        self.push_screen(self.PLACES[key].make())

    def jump(self, key: str) -> None:
        """Go somewhere from anywhere: back to the menu first, then in."""
        while len(self.screen_stack) > 2:
            self.pop_screen()
        self.go(key)

    def get_system_commands(self, screen: Screen[Any]) -> Iterable[SystemCommand]:
        for key, place in self.PLACES.items():
            yield SystemCommand(
                f"Go to {place.label}", place.hint, lambda key=key: self.jump(key)
            )  # fmt: skip
        if isinstance(screen, SlipScreen):
            for b in screen.KEYS:
                if b.show and b.description and "nothing" not in b.action:
                    yield SystemCommand(
                        f"{screen.NAME}: {b.description}", b.tooltip or b.description,
                        lambda a=b.action, s=screen: self._run(a, s),
                    )  # fmt: skip
        for name in colormaps.NAMES:
            yield SystemCommand(f"Colours: {name}", colormaps.DESCRIPTIONS[name],
                                lambda n=name: self.set_palette(n))  # fmt: skip
        yield from super().get_system_commands(screen)

    def _run(self, action: str, screen: SlipScreen) -> None:
        self.call_later(self.run_action, action, screen)

    # ---- shared tools -----------------------------------------------------------

    def aero(self, design: CarDesign) -> tuple[float, float, float]:
        """Fast numbers for the player's car, sharpened by their own tunnel runs."""
        g = self.lab.guess(design)
        return g.drag, g.downforce, g.balance

    def rival_aero(self, design: CarDesign) -> tuple[float, float, float]:
        """Numbers from the shipped model only, so rivals never depend on your tests."""
        g = default_surrogate().guess(design)
        return g.drag, g.downforce, g.balance

    def my_spec(self, density: float) -> CarSpec:
        return self.state.spec(*self.aero(self.state.design), density=density)

    def today(self) -> date:
        return date.today()

    def new_seed(self) -> int:
        """A season seed that changes from season to season but not from run to run."""
        number = int(self.store.setting("seasons", "0")) + 1
        self.store.set_setting("seasons", str(number))
        return number

    # ---- shapes -----------------------------------------------------------------

    def set_shape(self, shape: Shape) -> None:
        self.shape = shape
        self.store.set_setting("shape", shape.name)

    def find_shape(self, name: str) -> Shape:
        return self.store.shape(name) or library.builtin(name)

    def use_shape(self, name: str) -> None:
        self.set_shape(self.find_shape(name))

    def shape_choices(self) -> list[tuple[str, str]]:
        """Saved shapes first, then the ready-made ones."""
        mine = [s for s in self.store.shapes() if s.valid]
        names = {s.name for s in mine}
        rows = [(s.name, f"{s.name} (yours)") for s in mine]
        for name, make in library.BUILTIN.items():
            if name not in names:
                rows.append((name, f"{name}  {make().notes}".rstrip()))
        return rows

    # ---- settings and saves -------------------------------------------------------

    def set_palette(self, name: str) -> None:
        self.palette = name
        self.store.set_setting("palette", name)

    def next_palette(self) -> str:
        at = colormaps.NAMES.index(self.palette)
        self.set_palette(colormaps.NAMES[(at + 1) % len(colormaps.NAMES)])
        return self.palette

    def set_theme(self, name: str) -> None:
        self.theme = name
        self.store.set_setting("theme", name)

    def save_to(self, slot: int) -> None:
        self.store.save_game(slot, self.state.team, self.state.to_doc())

    def autosave(self) -> None:
        self.save_to(AUTOSAVE)
