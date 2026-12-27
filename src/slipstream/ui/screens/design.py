"""Drawing shapes, sweeping angles, the library, the optimizer and 3D slices."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Static

from slipstream.aero.runner import AeroResult, FlowPicture, Progress
from slipstream.aero.slices import SliceResult, Wing3D, Wing3DResult, run_slices, stack_frame
from slipstream.aero.sweep import SweepPoint, angles, find_stall, sweep, sweep_setup
from slipstream.aero.why import why_optimizer, why_result
from slipstream.export import files, stl
from slipstream.optimize import pareto
from slipstream.optimize.shape_opt import (
    Attempt,
    Goal,
    GoalKind,
    OptimizeReport,
    make_pool,
    optimize,
    quick_setup,
)  # fmt: skip
from slipstream.shapes import importer, library
from slipstream.shapes.scene import Setup, default_setup
from slipstream.shapes.shape import Shape
from slipstream.ui.base import SlipScreen, pair
from slipstream.ui.frameview import FrameView
from slipstream.ui.jobs import JobScreen
from slipstream.ui.screens.tunnel import TunnelScreen
from slipstream.ui.widgets import Ask, Pick, confirm, plain
from slipstream.viz.canvas import Series, chart
from slipstream.viz.sketch import draw_shape, shape_easel

ORANGE, BLUE, GREY = (255, 176, 46), (90, 190, 255), (120, 128, 145)


def _to_number(text: str, low: float, high: float) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if low <= value <= high else None


class DesignerScreen(SlipScreen):
    """Draw and edit side-on shapes."""

    NAME = "Shape designer"
    WHAT = "The side view of your shape. Drag the round dots to bend the outline."
    GUIDE = """
The front of the shape is on the left; the air comes from the left.

With the mouse: drag a dot to move it. Double-click empty space to add a dot.
With keys: Tab picks a dot, the arrow keys move it (Shift for bigger moves).

A shape can never cross over itself: if a move would break it, the dot stops early.

Start from a ready-made shape (l), type a wing code like 2412 (n), or import a drawing
(i): a simple SVG path, or a CSV file with x,y on each line.

WING CODES (NACA 4-digit): 2412 means 2% curved, curve peaks 40% back, 12% thick.
"""
    KEYS = [
        Binding("tab", "pick(1)", "Next dot"),
        Binding("shift+tab", "pick(-1)", "Previous dot", show=False),
        Binding("up", "move(0, 1)", "Move dot", key_display="←↑↓→", tooltip="Shift = big moves"),
        Binding("down", "move(0, -1)", show=False),
        Binding("left", "move(-1, 0)", show=False),
        Binding("right", "move(1, 0)", show=False),
        Binding("shift+up", "move(0, 5)", show=False),
        Binding("shift+down", "move(0, -5)", show=False),
        Binding("shift+left", "move(-5, 0)", show=False),
        Binding("shift+right", "move(5, 0)", show=False),
        Binding("a", "add", "Add dot", tooltip="Add a dot just after the chosen one"),
        Binding("x,delete", "remove", "Remove dot"),
        Binding("u,ctrl+z", "undo", "Undo"),
        Binding("o", "smooth", "Round/sharp", tooltip="Smooth curve or straight lines"),
        Binding("f", "flip", "Flip", tooltip="Turn upside down (lift becomes downforce)"),
        Binding("w", "wheels", "Wheels", tooltip="Add or remove wheels"),
        Binding("l", "load", "Ready-made"),
        Binding("n", "naca", "Wing code"),
        Binding("i", "import_file", "Import"),
        Binding("s", "save", "Save"),
        Binding("t", "test", "Test in tunnel"),
    ]

    def body(self) -> ComposeResult:
        with Horizontal():
            yield FrameView(classes="main", id="canvas")
            with Vertical(classes="side"):
                yield Static(id="facts")

    def on_mount(self) -> None:
        self.shape = self.slip.shape
        self.chosen = 0
        self.history: list[Shape] = []
        self.dragging = False
        self.canvas = self.query_one("#canvas", FrameView)
        self.redraw()

    def on_resize(self) -> None:
        self.call_after_refresh(self.redraw)

    def redraw(self) -> None:
        if self.canvas.size.width < 4:
            return
        if not self.dragging:
            self.easel = shape_easel(self.shape, self.canvas.size.width, self.canvas.size.height)
        self.canvas.show(
            draw_shape(self.shape, self.easel.cols, self.easel.rows, selected=self.chosen,
                       easel=self.easel)
        )  # fmt: skip
        edge = self.shape.outline()
        x, y = self.shape.points[self.chosen] if self.shape.points else (0.0, 0.0)
        many = len(self.shape.points) > 60
        self.query_one("#facts", Static).update(
            f"[b $accent]{plain(self.shape.name)}[/]\n\n"
            f"Dots       {len(self.shape.points)}{' (hidden: too many)' if many else ''}\n"
            f"Chosen     #{self.chosen + 1} at ({x:.3f}, {y:.3f})\n"
            f"Edges      {'rounded' if self.shape.smooth else 'straight'}\n"
            f"Height     {np.ptp(edge[:, 1]):.2f} x length\n"
            f"Wheels     {len(self.shape.wheels)}\n"
            f"Tags       {plain(', '.join(self.shape.tags) or 'none')}\n\n"
            f"{plain(self.shape.notes)}\n\n"
            "[dim]Taller shapes punch a bigger hole in the air. A long gentle tail lets it "
            "close again.[/]"
        )

    def change(self, new: Shape) -> None:
        """Swap in an edited shape, remembering the old one for undo."""
        if new == self.shape:
            return
        self.history = [*self.history[-99:], self.shape]
        self.shape = new
        self.chosen = min(self.chosen, len(new.points) - 1)
        self.slip.set_shape(new)
        self.redraw()

    # ---- mouse --------------------------------------------------------------

    def _spot(self, event: events.MouseEvent) -> tuple[float, float]:
        offset = self.canvas.content_region.offset
        return self.easel.units(event.screen_x - offset.x, event.screen_y - offset.y)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.widget is not self.canvas:
            return
        x, y = self._spot(event)
        k, far = self.shape.nearest_point(x, y)
        if k >= 0 and far * self.easel.scale < 8:
            self.chosen, self.dragging = k, True
            self.before_drag = self.shape
            self.capture_mouse()
            self.redraw()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self.dragging:
            self.shape = self.shape.move_point(self.chosen, *self._spot(event))
            self.redraw()

    def on_mouse_up(self) -> None:
        if self.dragging:
            self.dragging = False
            self.release_mouse()
            new, self.shape = self.shape, self.before_drag
            self.change(new)
            self.redraw()

    def on_click(self, event: events.Click) -> None:
        if event.widget is self.canvas and event.chain == 2:
            x, y = self._spot(event)
            if self.shape.nearest_point(x, y)[1] * self.easel.scale >= 8:
                self._insert(x, y)

    # ---- keys ------------------------------------------------------------------

    def action_pick(self, step: int) -> None:
        self.chosen = (self.chosen + step) % max(1, len(self.shape.points))
        self.redraw()

    def action_move(self, dx: int, dy: int) -> None:
        x, y = self.shape.points[self.chosen]
        new = self.shape.move_point(self.chosen, x + dx * 0.005, y + dy * 0.005)
        if new == self.shape:
            self.notify("That move would make the outline cross itself.", severity="warning")
        self.change(new)

    def _insert(self, x: float, y: float) -> None:
        new = self.shape.add_point(x, y)
        if new == self.shape:
            self.notify("A dot there would make the outline cross itself.", severity="warning")
            return
        self.chosen = new.nearest_point(x, y)[0]
        self.change(new)

    def action_add(self) -> None:
        pts = self.shape.array
        x, y = (pts[self.chosen] + pts[(self.chosen + 1) % len(pts)]) / 2
        self._insert(float(x), float(y))

    def action_remove(self) -> None:
        new = self.shape.remove_point(self.chosen)
        if new == self.shape:
            self.notify("That dot has to stay, or the shape would fall apart.")
        self.change(new)

    def action_undo(self) -> None:
        if not self.history:
            self.notify("Nothing to undo.")
            return
        self.shape = self.history.pop()
        self.chosen = min(self.chosen, len(self.shape.points) - 1)
        self.slip.set_shape(self.shape)
        self.redraw()

    def action_smooth(self) -> None:
        new = replace(self.shape, smooth=not self.shape.smooth)
        if new.problems():
            self.notify(new.problems()[0], severity="warning")
            return
        self.change(new)

    def action_flip(self) -> None:
        self.change(replace(self.shape.flipped(), wheels=()))

    def action_wheels(self) -> None:
        self.change(replace(
            self.shape, wheels=() if self.shape.wheels else library.hatchback().wheels, kind="car"
        ))  # fmt: skip

    def action_load(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.change(self.slip.find_shape(name))
                self.redraw()

        self.app.push_screen(Pick("Start from which shape?", self.slip.shape_choices()), chosen)

    def action_naca(self) -> None:
        def check(text: str) -> str | None:
            try:
                library.airfoil(text)
            except ValueError as exc:
                return str(exc).capitalize() + "."
            return None

        def done(text: str | None) -> None:
            if text:
                self.change(library.airfoil(text.strip().upper().removeprefix("NACA").strip()))

        self.app.push_screen(
            Ask("Wing code", "4 digits: curve, where it peaks, thickness. Try 2412 or 0012.",
                "2412", check), done,
        )  # fmt: skip

    def action_import_file(self) -> None:
        loaded: list[Shape] = []

        def check(text: str) -> str | None:
            try:
                loaded[:] = [importer.load(Path(text.strip()))]
            except ValueError as exc:
                return str(exc)
            return None

        def done(text: str | None) -> None:
            if text and loaded:
                self.change(loaded[0])

        self.app.push_screen(
            Ask("Import a shape", "Path to a .svg file (first path is used) or a .csv of x,y.", "",
                check), done,
        )  # fmt: skip

    def action_save(self) -> None:
        def tags(text: str | None) -> None:
            if text is None:
                return
            words = tuple(dict.fromkeys(t.strip().lower() for t in text.split(",") if t.strip()))
            self.change(replace(self.shape, tags=words))
            self.slip.store.save_shape(self.shape)
            self.notify(f"Saved {self.shape.name} to your library.", markup=False)

        def name(text: str | None) -> None:
            if text:
                self.change(replace(self.shape, name=text.strip()))
                self.app.push_screen(
                    Ask("Tags", "Words to find it by later, split by commas. Leave empty for none.",
                        ", ".join(self.shape.tags)), tags,
                )  # fmt: skip

        self.app.push_screen(
            Ask("Name your shape", "A shape with the same name will be replaced.", self.shape.name,
                lambda t: None if t.strip() else "Type a name."), name,
        )  # fmt: skip

    def action_test(self) -> None:
        self.app.push_screen(TunnelScreen())


class SweepScreen(JobScreen):
    """Try many angles and plot lift and drag."""

    NAME = "Angle sweep"
    WHAT = "One shape tried at many angles. Watch lift climb until the air lets go (stall)."
    GUIDE = """
The computer runs the tunnel once for each angle and draws two curves:

  blue    lift: how hard the air pushes it up (below zero is downforce)
  orange  drag: how hard the air pushes it back

STALL is the angle where the air can no longer follow the top of the wing. Lift stops
growing and drag shoots up. Small, slow models like ours often stall gently rather than
with a sudden drop.

Finished angles are remembered, so running the same sweep again is instant.
"""
    KEYS = [
        Binding("enter", "run", "Run sweep"),
        Binding("s", "shape", "Shape"),
        Binding("a", "range", "Angles", tooltip="Choose first, last and step"),
        Binding("d", "csv", "Save CSV"),
        Binding("x", "stop_job", "Stop"),
    ]

    def body(self) -> ComposeResult:
        with Horizontal():
            yield FrameView(classes="main", id="plot")
            with VerticalScroll(classes="side", can_focus=False):
                yield Static(id="facts")
                yield Static(id="status")
                yield Static(id="table")

    def on_mount(self) -> None:
        self.range = (-5.0, 20.0, 2.5)
        self.points: list[SweepPoint] = []
        self.refresh_all()

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_all)

    def refresh_all(self) -> None:
        a, b, step = self.range
        story = find_stall(self.points).message if self.points else "Press Enter to start."
        self.query_one("#facts", Static).update(
            f"[b $accent]{plain(self.slip.shape.name)}[/]\n"
            f"Angles {a:g} to {b:g} deg, every {step:g}\n\n[b]{plain(story)}[/]"
        )
        rows = [f"{'angle':>6} {'lift':>7} {'drag':>7}"]
        rows += [f"{p.angle:>6g} {p.result.lift:>7.3f} {p.result.drag:>7.3f}" for p in self.points]
        self.query_one("#table", Static).update("\n".join(rows) if self.points else "")
        plot = self.query_one("#plot", FrameView)
        xs = [p.angle for p in self.points]
        plot.show(chart(
            [Series(xs, [p.result.lift for p in self.points], BLUE, "lift"),
             Series(xs, [p.result.drag for p in self.points], ORANGE, "drag")],
            plot.size.width, plot.size.height, title="Lift and drag against angle",
            x_label="nose-up angle, degrees", zero_line=True,
        ))  # fmt: skip

    def action_run(self) -> None:
        shape = self.slip.shape
        setup = sweep_setup(shape, default_setup(shape))
        wanted = angles(*self.range)
        self.points = []
        self.refresh_all()

        def work(progress: Progress) -> list[SweepPoint]:
            def point(p: SweepPoint) -> None:
                self.from_job(self._add, p)

            count = [0]

            def runner(s: Shape, c: Setup) -> AeroResult:
                base = count[0]
                count[0] += 1
                return self.slip.lab.run_shape(
                    s,
                    c,
                    progress=lambda f: progress((base + f) / len(wanted)),
                )[0]

            return sweep(shape, setup, wanted, runner, point)

        self.start_job("Sweeping", work, lambda _: self.refresh_all())

    def _add(self, point: SweepPoint) -> None:
        self.points.append(point)
        self.refresh_all()

    def action_shape(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.slip.use_shape(name)
                self.points = []
                self.refresh_all()

        self.app.push_screen(Pick("Sweep which shape?", self.slip.shape_choices()), chosen)

    def action_range(self) -> None:
        def read(text: str) -> tuple[float, float, float] | None:
            try:
                a, b, step = (float(v) for v in text.replace(",", " ").split())
                if not (-30 <= a < b <= 45 and step >= 0.5):
                    return None
            except ValueError:
                return None
            return a, b, step

        def done(text: str | None) -> None:
            found = read(text) if text else None
            if found:
                self.range = found
                self.points = []
                self.refresh_all()

        self.app.push_screen(
            Ask("Angles to try", "First, last and step in degrees, like: -5 20 2.5",
                " ".join(f"{v:g}" for v in self.range),
                lambda t: None if read(t) else "Need three numbers, like: -5 20 2.5"), done,
        )  # fmt: skip

    def action_csv(self) -> None:
        if not self.points:
            self.notify("Run a sweep first.")
            return
        path = files.sweep_csv(self.points, files.new_path(f"sweep {self.slip.shape.name}", ".csv"))
        self.notify(f"Saved {path}", markup=False)


class LibraryScreen(JobScreen):
    """Your saved shapes, with a chart of the best trade-offs."""

    NAME = "Design library"
    WHAT = "Your saved shapes. The chart shows which ones are worth keeping."
    GUIDE = """
Every dot on the chart is a shape you have measured. Right means more drag (bad for speed).
Up means more downforce (good for grip).

The line joins the PARETO FRONT: shapes nothing else beats on both counts at once. A shape
below the line is simply a worse deal than one on it.

Shapes need measuring before they appear on the chart: pick one and press m.

3D PRINT: press e to save the shape as an STL block, sized in millimetres, for a real tunnel.
"""
    KEYS = [
        Binding("enter", "use", "Use shape"),
        Binding("m", "measure", "Measure"),
        Binding("slash", "search", "Search", tooltip="Find by name or tag"),
        Binding("t", "tags", "Tags"),
        Binding("w", "why", "Why", tooltip="Explain the last result"),
        Binding("e", "stl", "3D print file", tooltip="Save an STL file"),
        Binding("d", "csv", "All runs CSV"),
        Binding("delete", "remove", "Delete"),
        Binding("x", "stop_job", "Stop"),
    ]
    AUTO_FOCUS = "DataTable"
    DEFAULT_CSS = """
    LibraryScreen DataTable { width: 1fr; height: 1fr; }
    LibraryScreen #right { width: 1fr; height: 1fr; }
    LibraryScreen #front { height: 1fr; }
    LibraryScreen #status, LibraryScreen #facts { height: auto; padding: 0 1; }
    """

    def body(self) -> ComposeResult:
        with Horizontal():
            yield DataTable(cursor_type="row", zebra_stripes=True)
            with Vertical(id="right"):
                yield FrameView(id="front")
                yield Static(id="facts")
                yield Static(id="status")

    def on_mount(self) -> None:
        self.filter = ""
        self.query_one(DataTable).add_columns("Name", "Tags", "Drag", "Downforce")
        self.reload()

    def on_resize(self) -> None:
        self.call_after_refresh(self.draw_front)

    def reload(self) -> None:
        table = self.query_one(DataTable)
        row = table.cursor_row
        table.clear()
        self.shapes = self.slip.store.shapes(self.filter)
        found = {s.name: self.slip.lab.measured(s) for s in self.shapes if s.valid}
        self.results = {name: r for name, r in found.items() if r is not None}
        for s in self.shapes:
            r = self.results.get(s.name)
            numbers = (f"{r.drag:.3f}", f"{r.downforce:+.3f}") if r else ("?", "?")
            table.add_row(plain(s.name), plain(", ".join(s.tags)), *numbers)
        if self.shapes:
            table.move_cursor(row=min(row, len(self.shapes) - 1))
        if self.filter:
            note = f"Showing shapes that match '{self.filter}'. Press / to change."
        elif not self.shapes:
            note = "Empty for now. Draw something in the Shape designer and press s to save it."
        else:
            note = "? means not measured yet: press m."
        self.query_one("#facts", Static).update(plain(note))
        self.draw_front()

    def draw_front(self) -> None:
        names = list(self.results)
        drag = [self.results[n].drag for n in names]
        down = [self.results[n].downforce for n in names]
        best = pareto.front(drag, down)
        view = self.query_one("#front", FrameView)
        view.show(chart(
            [Series(drag, down, GREY, "all shapes", dots_only=True),
             Series([drag[k] for k in best], [down[k] for k in best], ORANGE, "best trade-offs")],
            view.size.width, view.size.height, title="Drag against downforce",
            x_label="drag (less is better)",
        ))  # fmt: skip

    @property
    def current(self) -> Shape | None:
        row = self.query_one(DataTable).cursor_row
        return self.shapes[row] if 0 <= row < len(self.shapes) else None

    def on_data_table_row_selected(self) -> None:
        self.action_use()

    def action_use(self) -> None:
        if self.current:
            self.slip.set_shape(self.current)
            self.notify(f"{self.current.name} is now your shape in every tool.", markup=False)

    def action_measure(self) -> None:
        shape = self.current
        if shape:
            self.start_job(
                f"Measuring {shape.name}",
                lambda p: self.slip.lab.run_shape(shape, default_setup(shape), progress=p),
                lambda _: self.reload(),
            )

    def action_why(self) -> None:
        shape = self.current
        if shape and shape.name in self.results:
            lines = why_result(self.results[shape.name], shape.name)
            self.query_one("#facts", Static).update(plain("\n".join(lines)))
        else:
            self.notify("Measure it first with m.")

    def action_search(self) -> None:
        def done(text: str | None) -> None:
            if text is not None:
                self.filter = text
                self.reload()

        self.app.push_screen(Ask("Search", "Part of a name or tag. Empty shows all.", self.filter),
                             done)  # fmt: skip

    def action_tags(self) -> None:
        shape = self.current
        if shape is None:
            return

        def done(text: str | None) -> None:
            if text is not None:
                words = tuple(
                    dict.fromkeys(t.strip().lower() for t in text.split(",") if t.strip())
                )
                self.slip.store.save_shape(replace(shape, tags=words))
                self.reload()

        self.app.push_screen(Ask("Tags", "Split by commas.", ", ".join(shape.tags)), done)

    def action_stl(self) -> None:
        shape = self.current
        if shape is None:
            return

        def read(text: str) -> tuple[float, float] | None:
            values = [_to_number(v, 5, 1000) for v in text.replace(",", " ").split()]
            if len(values) == 2 and values[0] and values[1]:
                return values[0], values[1]
            return None

        def done(text: str | None) -> None:
            size = read(text) if text else None
            if size:
                path = stl.shape_stl(shape, files.new_path(shape.name, ".stl"), *size)
                self.notify(f"Saved {path}. Open it in your slicer.", timeout=8, markup=False)

        self.app.push_screen(
            Ask("3D print size", "Length and width in millimetres.", "120 50",
                lambda t: None if read(t) else "Two numbers from 5 to 1000, like: 120 50"), done,
        )  # fmt: skip

    def action_csv(self) -> None:
        path = files.runs_csv(self.slip.store.runs(), files.new_path("all runs", ".csv"))
        self.notify(f"Saved {path}", markup=False)

    def action_remove(self) -> None:
        shape = self.current
        if shape is None:
            return

        def done(answer: str | None) -> None:
            if answer == "yes":
                self.slip.store.delete_shape(shape.name)
                self.reload()

        self.app.push_screen(confirm(f"Delete {shape.name} for good?"), done)


class OptimizeScreen(JobScreen):
    """The computer tweaks your shape again and again, keeping what works."""

    NAME = "Shape optimizer"
    WHAT = "The computer bends your shape a little, tests it, and keeps what works."
    GUIDE = """
Pick a goal and press Enter. Each round the computer makes 8 slightly different versions of
your shape, blows air over all of them at once, and learns which bends helped. The method is
called CMA-ES.

The chart shows the best score so far. Lower is better, so the line should step downhill.

It uses a coarse, quick tunnel for the many trials. When it finishes, check the winner in the
full Wind tunnel: small gains found on the coarse grid can vanish on the fine one.

Works on rounded shapes with up to 24 dots.
"""
    KEYS = [
        Binding("enter", "run", "Start"),
        Binding("x", "stop_job", "Stop"),
        Binding("g", "goal", "Goal"),
        Binding("c", "cap", "Drag limit", tooltip="Only accept shapes under this drag"),
        *pair("left", "right", "rounds", -2, 2, "Rounds"),
        Binding("s", "shape", "Shape"),
        Binding("k", "keep", "Keep best", tooltip="Save the winner to your library"),
        Binding("t", "test", "Test best"),
    ]
    GOALS: tuple[tuple[GoalKind, str], ...] = (
        ("least_drag", "Least drag"),
        ("most_downforce", "Most downforce"),
        ("best_ratio", "Most downforce per drag"),
    )
    DEFAULT_CSS = """
    OptimizeScreen #sketch { height: 1fr; }
    OptimizeScreen #progress { height: 1fr; }
    """

    def body(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="main"):
                yield FrameView(id="sketch")
                yield FrameView(id="progress")
            with VerticalScroll(classes="side", can_focus=False):
                yield Static(id="facts")
                yield Static(id="status")
                yield Static(id="why")

    def on_mount(self) -> None:
        self.goal = Goal("least_drag")
        self.rounds = 8
        self.attempts: list[Attempt] = []
        self.best: Attempt | None = None
        self.refresh_all()

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_all)

    def refresh_all(self) -> None:
        shape = self.best.shape if self.best else self.slip.shape
        sketch, plot = self.query_one("#sketch", FrameView), self.query_one("#progress", FrameView)
        if sketch.size.width < 4:
            return
        sketch.show(draw_shape(shape, sketch.size.width, sketch.size.height))
        line: list[float] = []
        for a in self.attempts:
            line.append(min(line[-1], a.score) if line else a.score)
        good = [(a.number, a.score) for a in self.attempts if line and a.score < line[0] + 1]
        plot.show(chart(
            [Series([n for n, _ in good], [s for _, s in good], GREY, "each try", dots_only=True),
             Series(list(range(len(line))), line, ORANGE, "best so far")],
            plot.size.width, plot.size.height, title="Score (lower is better)", x_label="tries",
        ))  # fmt: skip
        cap = f"{self.goal.drag_cap:.3f}" if self.goal.drag_cap is not None else "none"
        best = ""
        if self.best and self.best.result:
            r = self.best.result
            best = f"\n\n[b]Best so far[/]\nDrag {r.drag:.3f}   Downforce {r.downforce:+.3f}"
        self.query_one("#facts", Static).update(
            f"[b $accent]{plain(self.slip.shape.name)}[/]\n"
            f"Goal        {dict(self.GOALS)[self.goal.kind]}\nDrag limit  {cap}\n"
            f"Rounds      {self.rounds} x 8 tries{best}"
        )

    def action_run(self) -> None:
        shape, goal, rounds = self.slip.shape, self.goal, self.rounds
        setup = quick_setup(default_setup(shape))
        self.attempts, self.best = [], None
        self.query_one("#why", Static).update("")
        total = rounds * 8 + 1

        def work(progress: Progress) -> OptimizeReport:
            def tried(a: Attempt) -> None:
                self.from_job(self._tried, a)
                progress((a.number + 1) / total)

            pool = make_pool()
            try:
                return optimize(shape, setup, goal, generations=rounds, pool=pool,
                                on_attempt=tried)  # fmt: skip
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        self.start_job("Searching", work, self._finished)

    def _tried(self, attempt: Attempt) -> None:
        self.attempts.append(attempt)
        if self.best is None or attempt.score < self.best.score:
            self.best = attempt
        self.refresh_all()

    def _finished(self, out: OptimizeReport) -> None:
        self.refresh_all()
        if out.first.result and out.best.result:
            lines = why_optimizer(
                out.first.result, out.best.result, len(out.attempts), out.goal.words()
            )
            self.query_one("#why", Static).update("[b]Why[/]\n" + plain("\n".join(lines)))

    def action_goal(self) -> None:
        def done(kind: str | None) -> None:
            for key, _ in self.GOALS:
                if key == kind:
                    self.goal = replace(self.goal, kind=key)
            self.refresh_all()

        self.app.push_screen(Pick("What should it aim for?", self.GOALS), done)

    def action_cap(self) -> None:
        def done(text: str | None) -> None:
            if text is not None:
                cap = float(text) if text.strip() else None
                self.goal = replace(self.goal, drag_cap=cap)
                self.refresh_all()

        def check(text: str) -> str | None:
            if text.strip() and _to_number(text, 0.001, 10) is None:
                return "Type a number like 0.25, or leave it empty for no limit."
            return None

        now = "" if self.goal.drag_cap is None else f"{self.goal.drag_cap:g}"
        self.app.push_screen(
            Ask("Drag limit", "Shapes above this drag are rejected. Empty means no limit.", now,
                check), done,
        )  # fmt: skip

    def action_rounds(self, change: int) -> None:
        self.rounds = min(40, max(2, self.rounds + change))
        self.refresh_all()

    def action_shape(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.slip.use_shape(name)
                self.attempts, self.best = [], None
                self.refresh_all()

        self.app.push_screen(Pick("Improve which shape?", self.slip.shape_choices()), chosen)

    def action_keep(self) -> None:
        if self.best is None:
            self.notify("Run the optimizer first.")
            return
        base = self.slip.shape.name.removesuffix(" (tuned)")
        shape = replace(self.best.shape, name=f"{base} (tuned)",
                        tags=tuple(dict.fromkeys((*self.best.shape.tags, "tuned"))))  # fmt: skip
        self.slip.store.save_shape(shape)
        self.slip.set_shape(shape)
        self.notify(f"Saved {shape.name} and made it your shape.", markup=False)

    def action_test(self) -> None:
        shape = self.best.shape if self.best else self.slip.shape
        self.app.push_screen(TunnelScreen(shape.parts(), default_setup(shape), shape.name))


class SlicesScreen(JobScreen):
    """A simple 3D wing made of 2D slices."""

    NAME = "3D slices"
    WHAT = "Half a wing cut into slices, middle at the front, tip at the back."
    GUIDE = """
A real wing is 3D. Here we cut it into slices, run each slice in the 2D tunnel, and add them up.

  Taper   how much narrower the tip is than the middle
  Twist   how much the tip is turned compared with the middle

Air leaks round the tip of a real wing, from the pushing side to the sucking side, which
wastes lift. The slices cannot see that, so it is ESTIMATED with a textbook rule: lift fades
away toward the tip like the edge of an ellipse. Treat the 3D numbers as a good guess, not
a measurement.
"""
    KEYS = [
        Binding("enter", "run", "Run slices"),
        *pair("left", "right", "taper", -0.1, 0.1, "Taper"),
        *pair("down", "up", "twist", -1, 1, "Twist"),
        *pair("comma", "full_stop", "tip", -1, 1, "Angle", "Tilt of the middle slice"),
        *pair("minus", "plus", "count", -1, 1, "Slices"),
        Binding("s", "shape", "Shape"),
        Binding("x", "stop_job", "Stop"),
    ]

    def body(self) -> ComposeResult:
        with Horizontal():
            yield FrameView(classes="main", id="stack")
            with VerticalScroll(classes="side", can_focus=False):
                yield Static(id="facts")
                yield Static(id="status")
                yield Static(id="result")

    def on_mount(self) -> None:
        shape = self.slip.shape if self.slip.shape.kind == "wing" else library.airfoil("2412")
        self.wing = Wing3D(shape)
        self.done: list[SliceResult] = []
        self.refresh_all()

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_all)

    def refresh_all(self) -> None:
        w = self.wing
        self.query_one("#facts", Static).update(
            f"[b $accent]{plain(w.shape.name)}[/]\nSlices   {w.slices}\n"
            f"Taper    {w.taper:.1f} (tip / middle)\nTwist    {w.twist:+.0f} deg at the tip\n"
            f"Angle    {w.angle:+.0f} deg in the middle"
        )
        view = self.query_one("#stack", FrameView)
        if view.size.width < 4:
            return
        if self.done:
            view.show(stack_frame(self.done, view.size.width, view.size.height, self.slip.palette))
        else:
            view.show(draw_shape(w.shape, view.size.width, view.size.height))

    def _set(self, **changes: float) -> None:
        if self.busy:
            self.notify("Wait for the slices to finish, or press x to stop.")
            return
        self.wing = replace(self.wing, **changes)  # type: ignore[arg-type]
        self.done = []
        self.query_one("#result", Static).update("")
        self.refresh_all()

    def action_taper(self, change: float) -> None:
        self._set(taper=round(min(1.5, max(0.2, self.wing.taper + change)), 1))

    def action_twist(self, change: int) -> None:
        self._set(twist=min(15.0, max(-15.0, self.wing.twist + change)))

    def action_tip(self, change: int) -> None:
        self._set(angle=min(20.0, max(-20.0, self.wing.angle + change)))

    def action_count(self, change: int) -> None:
        self._set(slices=min(9, max(2, self.wing.slices + change)))

    def action_shape(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.wing = replace(self.wing, shape=self.slip.find_shape(name))
                self.done = []
                self.refresh_all()

        self.app.push_screen(Pick("Slice which shape?", self.slip.shape_choices()), chosen)

    def action_run(self) -> None:
        wing, setup = self.wing, replace(default_setup(self.wing.shape), nx=300, ny=120)
        self.done = []

        def work(progress: Progress) -> Wing3DResult:
            count = [0]

            def runner(shape: Shape, local: Setup) -> tuple[AeroResult, FlowPicture]:
                base = count[0]
                count[0] += 1
                result, picture = self.slip.lab.run_shape(
                    shape,
                    local,
                    need_picture=True,
                    progress=lambda f: progress((base + f) / wing.slices),
                )
                assert picture is not None
                return result, picture

            return run_slices(
                wing, setup, runner,
                lambda s: self.from_job(self._slice, s),
            )  # fmt: skip

        self.start_job("Slicing", work, self._total)

    def _slice(self, item: SliceResult) -> None:
        self.done.append(item)
        self.refresh_all()

    def _total(self, out: Wing3DResult) -> None:
        rows = [f"{'place':>6} {'angle':>6} {'lift':>7} {'drag':>7}"]
        rows += [
            f"{s.position:>6.0%} {s.angle:>6.1f} {s.result.lift:>7.3f} {s.result.drag:>7.3f}"
            for s in out.slices
        ]
        self.query_one("#result", Static).update(
            f"[b]Whole wing (estimated)[/]\nLift  {out.lift:+.3f}\nDrag  {out.drag:.3f}\n"
            f"Lost round the tips: {out.tip_loss:.0%} of the lift\n\n" + "\n".join(rows)
        )
