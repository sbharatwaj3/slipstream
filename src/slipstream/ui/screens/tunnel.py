"""The live wind tunnel, the written report, and the tutorial that runs in it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from slipstream.aero.runner import AeroResult, FlowPicture
from slipstream.aero.sweep import SweepPoint
from slipstream.aero.why import tunnel_report
from slipstream.export import files, report
from slipstream.shapes import library
from slipstream.shapes.scene import Setup, default_setup
from slipstream.shapes.shape import Part
from slipstream.ui.base import SlipScreen, pair
from slipstream.ui.frameview import FrameView
from slipstream.ui.jobs import JobScreen
from slipstream.ui.live import LiveTunnel
from slipstream.ui.widgets import Pick, bar, plain
from slipstream.viz.canvas import Series, chart
from slipstream.viz.flow import VIEWS, Window, explain

GROUNDS = ("none", "fixed", "moving")
GROUND_WORDS = {"none": "no floor", "fixed": "still floor", "moving": "moving floor"}


class TunnelScreen(JobScreen):
    """Watch air flow round the current shape."""

    NAME = "Wind tunnel"
    WHAT = "Air blows from left to right past your shape."
    GUIDE = """
Air comes in on the left at a steady speed. The computer moves it one tiny step at a
time, thousands of times a second, and works out how hard it pushes on your shape.

Five ways to look at it (press v):
  speed        fast air against slow air
  pressure     where the air pushes and where it sucks
  vorticity    where the air spins; the swirls behind are wasted energy
  streamlines  the paths the air follows
  smoke        little smoke dots, like a real tunnel

DRAG is the force pushing the shape backwards. LIFT is the force up; a race car wants the
opposite, DOWNFORCE. Both are shown as coefficients, so you can compare shapes fairly.

The Reynolds number says how "slippery" the air acts. Bigger means more swirls.

Wait until "settled" reaches 100 % before trusting the numbers: the first gust is messy.
Click anywhere in the picture to read the air at that spot. Scroll to zoom.
"""
    KEYS = [
        Binding("v", "view", "View", tooltip="Next way of drawing the air"),
        Binding("space", "pause", "Pause"),
        Binding("full_stop", "step", "Step", tooltip="Pause, then move 20 steps"),
        *pair("left", "right", "tilt", -1, 1, "Tilt", "Tip the nose down or up 1 degree"),
        *pair("down", "up", "height", -0.01, 0.01, "Height", "Raise or lower the shape"),
        Binding("g", "ground", "Floor", tooltip="No floor, still floor or moving floor"),
        *pair(
            "left_square_bracket",
            "right_square_bracket",
            "reynolds",
            0.67,
            1.5,
            "Reynolds",
            "Thicker or thinner air; thinner air makes more swirls",
        ),
        Binding("m", "model", "Model", tooltip="Swap between BGK and MRT solver maths"),
        Binding("s", "shape", "Shape", tooltip="Pick another shape"),
        Binding("c", "car", "My car", tooltip="Put your race car in the tunnel"),
        *pair("minus", "plus", "zoom", 0.8, 1.25, "Zoom", "Look closer; the mouse wheel works too"),
        Binding("equals_sign", "zoom(1.25)", show=False),
        Binding("p", "palette", "Colours"),
        Binding("w", "report", "Why report", tooltip="Careful run, then a written explanation"),
        Binding("e", "png", "Save PNG"),
        Binding("d", "csv", "Save CSV"),
        Binding("r", "restart", "Restart"),
    ]

    def __init__(
        self, parts: Sequence[Part] | None = None, setup: Setup | None = None, title: str = ""
    ) -> None:
        super().__init__()
        self._given = (list(parts), setup, title) if parts is not None and setup else None

    def body(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="main", id="stage"):
                yield LiveTunnel(id="live")
                yield FrameView(id="history")
            with VerticalScroll(classes="side", can_focus=False):
                yield Static(id="numbers")
                yield Static(id="settings")
                yield Static(id="status")

    DEFAULT_CSS = "TunnelScreen #history { height: 1fr; width: 1fr; }"

    def on_resize(self) -> None:
        self.call_after_refresh(self.share_space)

    def share_space(self) -> None:
        """Give the air the space it needs; the chart gets what is left over, if any."""
        room = self.query_one("#stage").size
        s = self.live.setup
        needs = -(-room.width * s.ny // (2 * s.nx))
        history = self.query_one("#history")
        history.display = room.height - needs >= 8
        self.live.styles.height = needs if history.display else "1fr"

    def on_mount(self) -> None:
        self.live = self.query_one(LiveTunnel)
        self.live.palette = self.slip.palette
        if self._given:
            parts, setup, self.subject = self._given
            assert setup is not None
            self.live.load(parts, setup)
        else:
            self._load_shape()
        self._describe()

    def _load_shape(self) -> None:
        shape = self.slip.shape
        self.subject = shape.name
        self.live.load(shape.parts(), default_setup(shape))
        self.live.zoom = Window()

    def _describe(self) -> None:
        self.say(explain(self.live.view_mode, self.live.palette) + ".")
        s = self.live.setup
        ride = f"{s.ride_height:.3f} x length" if s.ground != "none" else "free in the air"
        self.query_one("#settings", Static).update(
            f"[b]{plain(self.subject)}[/]\n"
            f"Angle       {s.angle:+.0f} deg\n"
            f"Floor       {GROUND_WORDS[s.ground]}\n"
            f"Height      {ride}\n"
            f"Reynolds    {s.reynolds:,.0f}\n"
            f"Maths       {s.model.upper()}\n"
            f"View        {self.live.view_mode}"
        )
        self._numbers()

    def _numbers(self) -> None:
        drag, lift = self.live.recent()
        push = f"Lift       {lift:+.3f}" if lift >= 0 else f"Downforce  {-lift:.3f}"
        ready = self.live.settled
        state = "paused" if self.live.paused else f"{self.live.steps_per_frame} steps a picture"
        self.query_one("#numbers", Static).update(
            f"[b $accent]Drag       {drag:.3f}[/]\n[b]{push}[/]\n"
            f"Settled    {ready:.0%} {'' if ready >= 1 else '(wait)'}\n[dim]{state}[/]"
        )

    def on_live_tunnel_updated(self) -> None:
        self._numbers()
        tunnel = self.live.tunnel
        if tunnel is None or self.live.frames % 12 or not self.query_one("#history").display:
            return
        skip = 300  # leave out the opening bang, which would squash the chart
        drag = tunnel.drag_history[skip:][-6000:]
        lift = tunnel.lift_history[skip:][-6000:]
        every = max(1, len(drag) // 300)
        view = self.query_one("#history", FrameView)
        first = len(tunnel.drag_history) - len(drag)
        xs = [first + k for k in range(0, len(drag), every)]
        view.show(chart(
            [Series(xs, drag[::every], (255, 176, 46), "drag"),
             Series(xs, lift[::every], (90, 190, 255), "lift")],
            view.size.width, view.size.height, title="Force over time", x_label="solver steps",
        ))  # fmt: skip

    def on_live_tunnel_unstable(self, event: LiveTunnel.Unstable) -> None:
        self.notify(
            f"The air went unstable, so I restarted at Reynolds {event.reynolds:,.0f}.",
            severity="warning",
        )
        self._describe()

    # ---- actions ----------------------------------------------------------------

    def action_view(self) -> None:
        at = VIEWS.index(self.live.view_mode)
        self.live.view_mode = VIEWS[(at + 1) % len(VIEWS)]
        self.live.draw()
        self._describe()

    def action_pause(self) -> None:
        self.live.paused = not self.live.paused
        self._numbers()

    def action_step(self) -> None:
        self.live.paused = True
        self.live.advance(20)
        self._numbers()

    def _change(self, **changes: object) -> None:
        self.live.load(self.live.parts, replace(self.live.setup, **changes), keep_air=True)  # type: ignore[arg-type]
        self._describe()

    def action_tilt(self, degrees: int) -> None:
        self._change(angle=min(30.0, max(-30.0, self.live.setup.angle + degrees)))

    def action_height(self, change: float) -> None:
        s = self.live.setup
        if s.ground == "none":
            self.notify("Height only matters with a floor. Press g to add one.")
            return
        self._change(ride_height=round(min(0.5, max(0.0, s.ride_height + change)), 3))

    def action_reynolds(self, factor: float) -> None:
        self._change(reynolds=min(1e5, max(100.0, self.live.setup.reynolds * factor)))

    def action_zoom(self, factor: float) -> None:
        self._zoom(factor)

    def _zoom(self, factor: float, at: tuple[float, float] | None = None) -> None:
        w = self.live.zoom
        zoom = min(8.0, max(1.0, w.zoom * factor))
        cx, cy = at or (w.cx, w.cy)
        if zoom == 1.0:
            cx = cy = 0.5
        elif w.zoom == 1.0 and at is None:
            # First zoom goes to the shape, not to empty air.
            s = self.live.setup
            cx, cy = s.nose + s.size / 2, 0.5 if s.ground == "none" else 0.2
        self.live.zoom = Window(cx, cy, zoom)
        self.live.draw()

    def action_ground(self) -> None:
        at = GROUNDS.index(self.live.setup.ground)
        self._change(ground=GROUNDS[(at + 1) % 3])

    def action_model(self) -> None:
        self._change(model="bgk" if self.live.setup.model == "mrt" else "mrt")

    def action_palette(self) -> None:
        self.live.palette = self.slip.next_palette()
        self.live.draw()
        self._describe()

    def action_restart(self) -> None:
        self.live.load(self.live.parts, self.live.setup)

    def action_shape(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.slip.use_shape(name)
                self._load_shape()
                self._describe()

        self.app.push_screen(Pick("Which shape?", self.slip.shape_choices()), chosen)

    def action_car(self) -> None:
        design = self.slip.state.design
        self.subject = "Your race car"
        self.live.load(design.parts(), design.setup())
        self._describe()

    def action_png(self) -> None:
        if self.live.frame is None:
            return
        path = files.frame_png(self.live.frame, files.new_path(self.subject, ".png"))
        self.notify(f"Saved {path}", markup=False)

    def action_csv(self) -> None:
        tunnel = self.live.tunnel
        if tunnel is None:
            return
        path = files.history_csv(
            tunnel.drag_history, tunnel.lift_history, files.new_path(self.subject, ".csv")
        )
        self.notify(f"Saved {path}", markup=False)

    def action_report(self) -> None:
        parts, setup, subject = self.live.parts, self.live.setup, self.subject
        self.live.paused = True
        self.start_job(
            "Careful run",
            lambda progress: self.slip.lab.run_parts(
                parts, setup, subject, progress=progress, need_picture=True
            ),
            lambda out: self._show_report(out, subject),
        )

    def _finish(self, message: str, problem: bool = False) -> None:
        super()._finish(message, problem)
        self.live.paused = False

    def _show_report(self, out: tuple[AeroResult, FlowPicture | None], subject: str) -> None:
        result, picture = out
        if picture is not None:
            self.app.push_screen(ReportScreen(result, picture, subject))

    def on_click(self, event: events.Click) -> None:
        if event.widget is self.live:
            text = self.live.probe(event.x, event.y)
            if text:
                self.status(text)

    def _wheel(self, event: events.MouseEvent, factor: float) -> None:
        if event.widget is self.live and self.live.size.width:
            event.stop()
            self._zoom(factor)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._wheel(event, 1.25)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._wheel(event, 0.8)


class ReportScreen(SlipScreen):
    """A written explanation of one careful run."""

    NAME = "Tunnel report"
    WHAT = "A written explanation of where the drag comes from and what to try next."
    GUIDE = """
The bars show how much of the total drag each area causes. Work on the longest bar first.

A minus number is good news: suction at that spot pulls the shape forward.

Press h for a web page version with charts that you can open in a browser or print.
"""
    KEYS = [
        Binding("h", "html", "Save web page", tooltip="HTML report with charts"),
        Binding("e", "png", "Save picture"),
    ]

    def __init__(
        self, result: AeroResult, picture: FlowPicture, subject: str,
        sweep: Sequence[SweepPoint] = (),
    ) -> None:  # fmt: skip
        super().__init__()
        self.result, self.picture, self.subject, self.sweep = result, picture, subject, sweep

    def body(self) -> ComposeResult:
        with VerticalScroll(can_focus=True):
            yield Static(
                "\n".join(tunnel_report(self.result, self.picture, self.subject)), markup=False,
                id="report",
            )  # fmt: skip

    DEFAULT_CSS = "ReportScreen #report { padding: 1 3; height: auto; }"

    def action_html(self) -> None:
        path = report.write(
            files.new_path(self.subject, ".html"), self.subject, self.result, self.picture,
            self.sweep, self.slip.palette,
        )  # fmt: skip
        self.notify(f"Saved {path}. Open it in any browser.", timeout=10, markup=False)

    def action_png(self) -> None:
        path = files.picture_png(
            self.picture, files.new_path(self.subject, ".png"), self.slip.palette
        )
        self.notify(f"Saved {path}", markup=False)


# ---- tutorial -------------------------------------------------------------------------

STEPS: tuple[tuple[str, str, str, str, dict[str, object]], ...] = (
    # title, text, shape, view, setup changes
    (
        "Meet the air",
        "Air is blowing from left to right past a round pole.\n\n"
        "Red means fast air. Blue means slow air.\n\n"
        "See how the air has to squeeze round the pole? It speeds up at the top and bottom, "
        "and leaves a slow blue trail behind.",
        "Round pole", "speed", {},
    ),
    (
        "Swirls are drag",
        "Now the colours show SPIN. Red spins one way, blue spins the other.\n\n"
        "The swirls behind the pole are drag. The pole has to feed them energy all the time, "
        "and that is what holds it back.\n\n"
        "Watch them peel off: top, bottom, top, bottom.",
        "Round pole", "vorticity", {},
    ),
    (
        "A better shape",
        "Same air, but a teardrop. Its long tail lets the air close up gently.\n\n"
        "Hardly any swirls, so hardly any drag. A small change of shape makes a huge "
        "difference.",
        "Teardrop", "vorticity", {},
    ),
    (
        "Push and suck",
        "These colours show PRESSURE. Red air is pushing. Blue air is sucking.\n\n"
        "The brick has a big push on its face and a big suck on its back. Both shove it "
        "backwards. That is why bricks make bad cars.",
        "Brick", "pressure", {},
    ),
    (
        "How wings lift",
        "This is a wing, tipped up 8 degrees.\n\n"
        "Air sucks on the top and pushes on the bottom, so the wing goes up.\n\n"
        "Tip it too far and the air lets go of the top. That is called STALL. The Angle sweep "
        "screen finds that angle for you.",
        "NACA 2412", "pressure", {"angle": 8.0},
    ),
    (
        "Upside down is grip",
        "Race cars use wings upside down.\n\n"
        "Now the suck is underneath, so the wing gets pulled into the road. That is DOWNFORCE. "
        "More downforce means more grip, so you can take corners faster.",
        "NACA 6412 (inverted)", "pressure", {"angle": -6.0},
    ),
    (
        "Ground effect",
        "Here is a floor with a ramp at the back, close to a moving road.\n\n"
        "Air rushes through the narrow gap. Fast air sucks. So the floor pulls the car down, "
        "with very little drag. Magic!",
        "Diffuser block", "speed", {},
    ),
    (
        "A whole car",
        "Now a hatchback with spinning wheels, drawn with smoke.\n\n"
        "Look at the messy air behind its flat back. That hole in the air is most of its "
        "drag.\n\n"
        "In the Shape designer you can drag its points about and fix it.",
        "Pebble hatchback", "smoke", {},
    ),
    (
        "Go racing",
        "You know the big ideas now:\n\n"
        "  - Slow swirly air behind = drag\n"
        "  - Suction underneath = grip\n"
        "  - More grip usually costs more drag\n\n"
        "In the Garage seven dials change your race car. On a twisty track choose grip. On a "
        "fast track choose low drag.\n\n"
        "Try the Campaign next. Press Esc to go to the menu.",
        "Lowline racer", "streamlines", {},
    ),
)  # fmt: skip


class TutorialScreen(SlipScreen):
    """Nine short lessons, each with a live tunnel."""

    NAME = "Tutorial"
    WHAT = "Short lessons. Read the box on the right while the air does its thing."
    GUIDE = """
Each step shows one idea with a real running tunnel. Go at your own pace.

Press n (or Enter) for the next step and b to go back. You can leave at any time;
the tutorial remembers where you were.
"""
    KEYS = [
        Binding("n,enter,right", "next", "Next"),
        Binding("b,left", "previous", "Previous"),
        Binding("space", "pause", "Pause"),
        Binding("v", "view", "Other views"),
    ]
    DEFAULT_CSS = "TutorialScreen .side { width: 46; }"

    def body(self) -> ComposeResult:
        with Horizontal():
            yield LiveTunnel(classes="main")
            with Vertical(classes="side"):
                yield Static(id="lesson")
                yield Static(id="reading")

    def on_mount(self) -> None:
        self.live = self.query_one(LiveTunnel)
        self.live.palette = "rainbow"
        self.at = min(self.slip.state.tutorial_step, len(STEPS) - 1)
        self._open()

    def _open(self) -> None:
        title, text, shape_name, view, changes = STEPS[self.at]
        shape = library.builtin(shape_name)
        self.live.view_mode = view  # type: ignore[assignment]
        self.live.load(shape.parts(), replace(default_setup(shape), **changes))  # type: ignore[arg-type]
        self.query_one("#lesson", Static).update(
            f"[b $accent]{self.at + 1} of {len(STEPS)}: {plain(title)}[/]\n\n{plain(text)}\n\n"
            f"[dim]{bar(self.at, 0, len(STEPS) - 1, 30)}[/]"
        )
        self.say(explain(self.live.view_mode) + ".")
        if self.slip.state.tutorial_step != self.at:
            self.slip.state.tutorial_step = self.at
            self.slip.autosave()

    def on_live_tunnel_updated(self) -> None:
        drag, lift = self.live.recent()
        push = f"lift {lift:+.2f}" if lift >= 0 else f"downforce {-lift:.2f}"
        self.query_one("#reading", Static).update(f"Right now: drag [b]{drag:.2f}[/], {push}")

    def action_next(self) -> None:
        if self.at + 1 < len(STEPS):
            self.at += 1
            self._open()
        else:
            self.notify("That was the last step. Try the Campaign next!")

    def action_previous(self) -> None:
        if self.at > 0:
            self.at -= 1
            self._open()

    def action_pause(self) -> None:
        self.live.paused = not self.live.paused

    def action_view(self) -> None:
        at = VIEWS.index(self.live.view_mode)
        self.live.view_mode = VIEWS[(at + 1) % len(VIEWS)]
        self.live.draw()
        self.say(explain(self.live.view_mode) + ".")
