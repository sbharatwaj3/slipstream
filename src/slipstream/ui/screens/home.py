"""Main menu, saves, settings and the smoke photo comparison."""

from __future__ import annotations

from dataclasses import replace

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, OptionList, Static
from textual.widgets.option_list import Option

from slipstream import bench, paths
from slipstream.race.state import GameState
from slipstream.shapes.scene import default_setup
from slipstream.store.db import AUTOSAVE, SLOTS
from slipstream.store.migrations import SaveError
from slipstream.ui.base import SlipScreen, pair
from slipstream.ui.frameview import FrameView
from slipstream.ui.jobs import JobScreen
from slipstream.ui.live import LiveTunnel
from slipstream.ui.widgets import Ask, Pick, confirm, plain
from slipstream.viz import colormaps, photo

LOGO = r"""
⠤⠤⠤⠤⠒⠒⠊⠉⠉⠉⠉⠒⠒⠤⠤⢄⣀⣀
⣀⡠⠤⠒⣉⣤⣶⣶⣶⣶⣤⣄⠉⠒⠤⢄⣀⣀     S L I P S T R E A M
⠤⠒⣡⣶⣿⣿⣿⣿⣿⣿⣿⣿⣿⣶⣤⣀⠉⠒     your wind tunnel and race team
⠤⠤⠙⢿⡿⠛⠛⠛⠛⠛⠛⠛⠛⢿⡿⠛⠒⠒
"""


class HomeScreen(SlipScreen):
    """The front door."""

    NAME = "Slipstream"
    WHAT = "The main menu of your wind tunnel and race team. Pick something and press Enter."
    GUIDE = """
Slipstream has two halves.

THE LAB: draw a shape, watch real simulated air flow round it, and learn what makes drag.
THE RACE TEAM: build a race car from seven dials and take it racing.

New here? Start with the Tutorial. It takes about five minutes.

On every screen: ? shows help, Ctrl+P jumps to any screen, Esc goes back. The keys that work
are always listed along the bottom, and you can click them.
"""
    KEYS = [
        Binding("up,down", "nothing", "Move", key_display="↑/↓"),
        Binding("enter", "nothing", "Open", tooltip="Open the highlighted screen"),
        Binding("q", "app.quit", "Quit"),
    ]
    AUTO_FOCUS = "OptionList"
    DEFAULT_CSS = """
    HomeScreen #logo { height: 6; color: $accent; padding: 0 1; text-wrap: nowrap; }
    HomeScreen OptionList { width: 1fr; height: 1fr; border: none; }
    """

    def body(self) -> ComposeResult:
        yield Static(LOGO.strip("\n"), id="logo", markup=False)
        with Horizontal():
            yield OptionList(
                *[
                    Option(f"[b]{s.label:<20}[/] [dim]{plain(s.hint)}[/]", id=key)
                    for key, s in self.slip.PLACES.items()
                ]
            )
            with Vertical(classes="side"):
                yield Static(id="team")

    def on_mount(self) -> None:
        self.refresh_team()

    def on_resize(self) -> None:
        self.query_one("#logo").display = self.size.height >= 30 and self.size.width >= 76

    def on_screen_resume(self) -> None:
        if self.query("#team"):
            self.refresh_team()

    def refresh_team(self) -> None:
        s = self.slip.state
        ready = "ready" if self.slip.ready else "warming up (first launch only)..."
        self.query_one("#team", Static).update(
            f"[b $accent]{plain(s.team)}[/]\nStars    {s.stars} of 36\n"
            f"Credits  {s.budget.money:,.0f}\nTunnel   {s.budget.hours:g} hours\n\n"
            f"Shape    {plain(self.slip.shape.name)}\nTrack    {plain(self.slip.track.name)}\n\n"
            f"Solver   {ready}"
        )

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_id:
            self.slip.go(event.option_id)

    def action_nothing(self) -> None: ...

    def action_back(self) -> None:
        self.notify("You are at the main menu. Press q to quit.")


class SavesScreen(SlipScreen):
    """Five save slots plus an autosave."""

    NAME = "Saves"
    WHAT = "Your saved games. The game also saves itself after every important change."
    GUIDE = """
Slots 1 to 5 are yours. The autosave slot is written by the game, so you can always get back
to where you were.

Old saves from earlier versions of the game are upgraded when you load them.
"""
    KEYS = [
        Binding("enter", "load", "Load"),
        Binding("s", "save", "Save here"),
        Binding("n", "new", "New team"),
        Binding("delete", "delete", "Empty slot"),
    ]
    AUTO_FOCUS = "DataTable"
    ORDER = (AUTOSAVE, *SLOTS)

    def body(self) -> ComposeResult:
        yield DataTable(cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns("Slot", "Team", "Saved (UTC)")
        self.reload()

    def reload(self) -> None:
        table = self.query_one(DataTable)
        row = table.cursor_row
        table.clear()
        used = {s.slot: s for s in self.slip.store.slots()}
        for slot in self.ORDER:
            info = used.get(slot)
            name = "Autosave" if slot == AUTOSAVE else str(slot)
            when = info.updated.replace("T", " ")[:19] if info else ""
            table.add_row(name, plain(info.title) if info else "[dim]empty[/]", when)
        table.move_cursor(row=row)

    @property
    def slot(self) -> int:
        return self.ORDER[max(0, self.query_one(DataTable).cursor_row)]

    def on_data_table_row_selected(self) -> None:
        self.action_load()

    def action_load(self) -> None:
        try:
            doc = self.slip.store.load_game(self.slot)
            if doc is None:
                self.notify("That slot is empty.")
                return
            self.slip.state = GameState.from_doc(doc)
        except SaveError as exc:
            self.notify(str(exc), severity="error", markup=False)
            return
        self.notify(f"Welcome back, {self.slip.state.team}!", markup=False)

    def action_save(self) -> None:
        slot = self.slot
        if slot == AUTOSAVE:
            self.notify("The autosave slot looks after itself. Pick slot 1 to 5.")
            return

        def done(answer: str | None) -> None:
            if answer == "yes":
                self.slip.save_to(slot)
                self.notify(f"Saved in slot {slot}.")
                self.reload()

        if any(s.slot == slot for s in self.slip.store.slots()):
            self.app.push_screen(confirm(f"Replace the save in slot {slot}?"), done)
        else:
            done("yes")

    def action_delete(self) -> None:
        slot = self.slot

        def done(answer: str | None) -> None:
            if answer == "yes":
                self.slip.store.delete_game(slot)
                self.reload()

        self.app.push_screen(confirm("Empty this slot for good?"), done)

    def action_new(self) -> None:
        def done(name: str | None) -> None:
            if name:
                self.slip.state = GameState(team=name.strip())
                self.slip.autosave()
                self.reload()
                self.notify("New team started. Save it in a slot to keep it.")

        self.app.push_screen(
            Ask("Name your team", "Starts fresh. Save your old team in a slot first!", "",
                lambda t: None if 0 < len(t.strip()) <= 30 else "Use 1 to 30 letters."), done,
        )  # fmt: skip


class SettingsScreen(JobScreen):
    """Looks, colours and a speed test."""

    NAME = "Settings"
    WHAT = "Change how things look, and check how fast your computer runs the air."
    GUIDE = """
COLOUR MAPS: "rainbow" matches the tutorial. The others are safe for colour-blind eyes,
because they always go from dark to light.

SPEED TEST: measures how many tiny time steps the solver does each second, how many pictures
it can draw, and how long a full lap simulation takes.
"""
    KEYS = [
        Binding("t", "theme", "Theme"),
        Binding("c", "colours", "Colour map"),
        Binding("b", "bench", "Speed test"),
        Binding("o", "tutorial", "Restart tutorial"),
    ]

    def body(self) -> ComposeResult:
        with VerticalScroll(can_focus=False):
            yield Static(id="facts")
            yield FrameView(id="scale")
            yield Static(id="status")

    DEFAULT_CSS = """
    SettingsScreen #scale { height: 2; }
    SettingsScreen #facts, SettingsScreen #status { height: auto; padding: 1 2; }
    """

    def on_mount(self) -> None:
        self.refresh_all()

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_all)

    def refresh_all(self) -> None:
        import numpy as np

        from slipstream.viz.canvas import Frame

        name = self.slip.palette
        self.query_one("#facts", Static).update(
            f"Theme       [b]{plain(self.app.theme)}[/]\nColour map  [b]{name}[/]  "
            f"{colormaps.DESCRIPTIONS[name]}\nYour files  {plain(str(paths.home()))}\n\n"
            "Slow air to fast air looks like this:"
        )
        view = self.query_one("#scale", FrameView)
        width = max(10, view.size.width)
        frame = Frame.blank(width, 2)
        frame.bg[:] = colormaps.colourise(np.arange(width), 0, width, colormaps.sequential(name))
        view.show(frame)

    def action_theme(self) -> None:
        def done(name: str | None) -> None:
            if name:
                self.slip.set_theme(name)
                self.refresh_all()

        self.app.push_screen(Pick("Theme", [(t, t) for t in sorted(self.app.available_themes)]),
                             done)  # fmt: skip

    def action_colours(self) -> None:
        def done(name: str | None) -> None:
            if name:
                self.slip.set_palette(name)
                self.refresh_all()

        rows = [(n, f"{n}: {colormaps.DESCRIPTIONS[n]}") for n in colormaps.NAMES]
        self.app.push_screen(Pick("Colour map", rows), done)

    def action_bench(self) -> None:
        self.start_job("Measuring", lambda _: bench.report(), self.status)

    def action_tutorial(self) -> None:
        self.slip.state.tutorial_step = 0
        self.slip.autosave()
        self.notify("The tutorial will start from the first step.")


class PhotoScreen(SlipScreen):
    """A photo of real smoke next to the simulated air."""

    NAME = "Smoke photo"
    WHAT = "Left: your photo of real smoke. Right: the simulated air round your shape."
    GUIDE = """
Took a picture in a real wind tunnel? Load it here and compare it with the simulation.

What to look for:
  - Does the air let go of the surface at the same place?
  - Is the messy trail behind about as tall?
  - Do the smoke lines squeeze together over the top in the same way?

Turn the shape (left and right arrows) until it matches your photo. If the air in your photo
comes from the right, press f to flip it. JPG and PNG both work. The photo never leaves your
computer.
"""
    KEYS = [
        Binding("o", "open", "Open photo"),
        Binding("f", "flip", "Flip photo"),
        Binding("b", "boost", "Contrast", tooltip="Stretch contrast so faint smoke shows"),
        *pair("left", "right", "tilt", -1, 1, "Tilt"),
        Binding("s", "shape", "Shape"),
        Binding("v", "view", "Smoke/lines"),
    ]
    DEFAULT_CSS = """
    PhotoScreen #photo { width: 1fr; }
    PhotoScreen #note { width: 1fr; height: 1fr; padding: 2 3; }
    """

    def body(self) -> ComposeResult:
        with Horizontal():
            yield Static(
                "No photo yet. Press o and type the path to a picture of smoke flow.", id="note"
            )
            yield FrameView(id="photo")
            yield LiveTunnel(classes="main")

    def on_mount(self) -> None:
        self.picture: object = None
        self.flipped, self.boosted = False, True
        self.query_one("#photo").display = False
        self.live = self.query_one(LiveTunnel)
        self.live.view_mode, self.live.palette = "smoke", self.slip.palette
        self._load()

    def _load(self) -> None:
        shape = self.slip.shape
        self.live.load(shape.parts(), default_setup(shape))

    def on_resize(self) -> None:
        self.call_after_refresh(self.draw)

    def draw(self) -> None:
        if self.picture is None:
            return
        view = self.query_one("#photo", FrameView)
        if view.size.width > 4:
            view.show(photo.to_frame(
                self.picture, view.size.width, view.size.height,  # type: ignore[arg-type]
                boost=self.boosted, flip=self.flipped,
            ))  # fmt: skip

    def action_open(self) -> None:
        def check(text: str) -> str | None:
            try:
                self.picture = photo.load(text.strip())
            except ValueError as exc:
                return str(exc).capitalize()
            return None

        def done(text: str | None) -> None:
            if text:
                self.query_one("#note").display = False
                self.query_one("#photo").display = True
                self.call_after_refresh(self.draw)

        self.app.push_screen(Ask("Open a photo", "Path to a JPG or PNG file.", "", check), done)

    def action_flip(self) -> None:
        self.flipped = not self.flipped
        self.draw()

    def action_boost(self) -> None:
        self.boosted = not self.boosted
        self.draw()

    def action_tilt(self, degrees: int) -> None:
        angle = min(30.0, max(-30.0, self.live.setup.angle + degrees))
        self.live.load(self.live.parts, replace(self.live.setup, angle=angle), keep_air=True)
        self.say(f"Left: your photo. Right: {self.slip.shape.name} tipped {angle:+.0f} degrees.")

    def action_shape(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.slip.use_shape(name)
                self._load()

        self.app.push_screen(Pick("Compare which shape?", self.slip.shape_choices()), chosen)

    def action_view(self) -> None:
        self.live.view_mode = "streamlines" if self.live.view_mode == "smoke" else "smoke"
        self.live.draw()
