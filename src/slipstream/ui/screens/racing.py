"""Garage, tracks, campaign, season, chase and the daily challenge."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Static

from slipstream import paths
from slipstream.aero.runner import AeroResult, FlowPicture
from slipstream.aero.why import compare_lap, why_result
from slipstream.export import files
from slipstream.race import season
from slipstream.race.campaign import CHALLENGES, Challenge, attempt, clicks_used
from slipstream.race.car import DIALS, CarDesign, CarSpec
from slipstream.race.chase import Chase, tandem
from slipstream.race.daily import challenge_for
from slipstream.race.lapsim import Lap, simulate_lap
from slipstream.race.state import RUN_HOURS, RUN_MONEY, UPGRADES, NotEnough
from slipstream.race.track import Track, from_drawing, generate, load_file
from slipstream.ui.base import SlipScreen, pair
from slipstream.ui.frameview import FrameView
from slipstream.ui.jobs import JobScreen
from slipstream.ui.screens.tunnel import ReportScreen, TunnelScreen
from slipstream.ui.widgets import Ask, Pick, bar, confirm, plain, stars
from slipstream.viz.canvas import Dots, Frame, Series, chart, dots_to_frame
from slipstream.viz.sketch import ACCENT, COOL, Easel, draw_car, draw_track


def money(value: float) -> str:
    return f"{value:,.0f} cr"


def clock(seconds: float) -> str:
    """1:23.45 style."""
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:05.2f}"


class GarageScreen(JobScreen):
    """Seven dials that shape your race car."""

    NAME = "Garage"
    WHAT = "Your race car from the side. Turn the dials to change its shape."
    GUIDE = """
Up and down choose a dial; left and right turn it. The numbers on the right change at once.

Those instant numbers are a GUESS from a fast model that has studied hundreds of real tunnel
runs. The +/- shows how unsure it is. Press t for a real tunnel run of exactly this car. It
costs credits and tunnel hours, and it makes later guesses near this car sharper. Asking
again for a car you already tested is free.

DRAG slows you on the straights. DOWNFORCE presses the tyres down so you corner faster.
BALANCE is where the downforce pushes: near 55% is ideal. Far from that, one end of the car
slides first and some grip is wasted.

The wheels are drawn as ghosts: the tunnel sees a slice down the middle of the car, and the
wheels sit either side of it. Their drag is added as a fixed amount.

In a challenge, press Enter to hand in your car and collect stars.
"""
    KEYS = [
        *pair("up", "down", "choose", -1, 1, "Choose dial"),
        *pair("left", "right", "turn", -1, 1, "Turn dial"),
        Binding("enter", "submit", "Lap / hand in", tooltip="Lap time, or hand in a challenge"),
        Binding("t", "tunnel_test", "Tunnel test", tooltip="A real run: costs credits and hours"),
        Binding("w", "why", "Why", tooltip="Report on the last tunnel test of this car"),
        Binding("v", "watch", "Watch air", tooltip="See this car in the live tunnel"),
        Binding("u", "upgrades", "Upgrades"),
        Binding("r", "reset", "Standard car"),
        Binding("x", "stop_job", "Stop"),
    ]
    DEFAULT_CSS = """
    GarageScreen #car { height: 1fr; min-height: 6; }
    GarageScreen #dials { height: auto; padding: 0 1; }
    GarageScreen #track { height: 1fr; min-height: 0; }
    """

    def __init__(self, challenge: Challenge | None = None, daily: date | None = None) -> None:
        super().__init__()
        self.challenge, self.daily = challenge, daily
        if challenge:
            self.title_line = f"{challenge.brief} {challenge.goal}"

    def body(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="main"):
                yield FrameView(id="car")
                yield Static(id="dials")
                yield FrameView(id="track")
            with VerticalScroll(classes="side", can_focus=False):
                yield Static(id="numbers")
                yield Static(id="status")
                yield Static(id="result")

    def on_mount(self) -> None:
        self.row = 0
        self.last_lap: float | None = None
        self.lap: Lap | None = None
        if self.challenge:
            self.slip.state.design = self.challenge.rules.fix(self.slip.state.design)
            self.say(self.title_line)
            self.query_one("#result", Static).update(f"[dim]{plain(self.challenge.title)}[/]")
        self.refresh_all()

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_all)

    @property
    def course(self) -> Track:
        if self.challenge and self.challenge.tracks:
            return self.challenge.tracks[0].build()
        return self.slip.track

    def refresh_all(self) -> None:
        state = self.slip.state
        design = state.design
        car = self.query_one("#car", FrameView)
        if car.size.width < 4:
            return
        car.show(draw_car(design, car.size.width, car.size.height))
        lines = []
        slider = 20 if car.size.width >= 50 else 8
        for k, dial in enumerate(DIALS):
            value = getattr(design, dial.key)
            shown = f"{value:.0f} deg" if dial.unit == "deg" else f"{value:.3g}"
            open_ = self.challenge is None or self.challenge.rules.is_open(dial.key)
            line = f"{dial.label:<17}{bar(value, dial.low, dial.high, slider)}  {shown}"
            if not open_:
                lines.append(f"[dim]  {line}  (locked)[/]")
            elif k == self.row:
                lines.append(f"[b $accent]> {line}[/]")
            else:
                lines.append(f"  {line}")
        lines.append(f"\n[i]{plain(DIALS[self.row].help)}[/]")
        self.query_one("#dials", Static).update("\n".join(lines))
        guess = self.slip.lab.guess(design)
        spec = state.spec(guess.drag, guess.downforce, guess.balance, self.course.density)
        tested = self.slip.lab.car_tested(design)
        kind = "[b $success]tested in the tunnel[/]" if tested else "[dim]fast guess[/]"
        extra = ""
        if self.challenge and self.challenge.rules.max_clicks is not None:
            extra = f"\nClicks used {clicks_used(design)} of {self.challenge.rules.max_clicks}"
        self.query_one("#numbers", Static).update(
            f"[b]{plain(state.team)}[/]  {kind}\n"
            f"Drag       {guess.drag:.3f} +/-{guess.drag_error:.3f}\n"
            f"Downforce  {guess.downforce:.3f} +/-{guess.downforce_error:.3f}\n"
            f"Balance    {guess.balance:.0%} (ideal 55%)\n\n"
            f"Drag area       {spec.drag_area:.2f} m2\n"
            f"Downforce area  {spec.downforce_area:.2f} m2\n"
            f"Weight          {spec.mass:.0f} kg\n"
            f"Power           {spec.power / 1000:.0f} kW\n\n"
            f"Credits  {money(state.budget.money)}\n"
            f"Tunnel   {state.budget.hours:g} hours left{extra}"
        )
        self.draw_course()

    def draw_course(self) -> None:
        view = self.query_one("#track", FrameView)
        if view.size.height >= 5 and view.size.width >= 20:
            speed = self.lap.speed if self.lap else None
            view.show(draw_track(self.course, view.size.width, view.size.height, speed=speed,
                                 palette=self.slip.palette))  # fmt: skip

    def action_choose(self, step: int) -> None:
        self.row = (self.row + step) % len(DIALS)
        self.refresh_all()

    def action_turn(self, step: int) -> None:
        dial = DIALS[self.row]
        if self.challenge and not self.challenge.rules.is_open(dial.key):
            self.notify("That dial is locked in this challenge.")
            return
        self.slip.state.design = self.slip.state.design.nudge(dial.key, step)
        self.lap = None
        self.refresh_all()

    def action_reset(self) -> None:
        fresh = CarDesign()
        self.slip.state.design = self.challenge.rules.fix(fresh) if self.challenge else fresh
        self.lap = None
        self.refresh_all()

    def action_submit(self) -> None:
        if self.challenge:
            self._hand_in(self.challenge)
            return
        course = self.course
        spec = self.slip.my_spec(course.density)
        self.lap = simulate_lap(spec, course)
        text = (
            f"[b]{plain(course.name)}[/]\nLap        {clock(self.lap.time)}\n"
            f"Top speed  {self.lap.top_speed * 3.6:.0f} km/h\n"
            f"Slowest    {self.lap.slowest * 3.6:.0f} km/h\n{plain(course.describe())}"
        )
        if self.last_lap is not None:
            text += "\n" + compare_lap(self.last_lap, self.lap.time)
        self.last_lap = self.lap.time
        self.query_one("#result", Static).update(text)
        self.draw_course()

    def _hand_in(self, challenge: Challenge) -> None:
        state = self.slip.state
        out = attempt(challenge, state.design, self.slip.aero)
        text = f"[b $accent]{stars(out.stars)}[/]\n{plain(out.message)}"
        if self.daily is not None:
            if out.legal and self.slip.store.record_daily(
                self.daily.isoformat(), out.value, out.stars, state.design.to_dict()
            ):
                text += "\n[b]New best for today![/]"
        elif out.legal:
            before = int(state.campaign.get(challenge.id, {"stars": 0})["stars"])
            state.record(challenge.id, out.stars, out.value, challenge.lower_is_better)
            gained = max(0, out.stars - before)
            if gained:
                state.budget.earn(60_000 * gained, 6 * gained)
                text += f"\nReward: {money(60_000 * gained)} and {6 * gained} tunnel hours."
        if challenge.tracks and out.legal:
            self.lap = simulate_lap(out.spec, self.course)
        self.query_one("#result", Static).update(text)
        self.slip.autosave()
        self.refresh_all()

    def action_tunnel_test(self) -> None:
        design, budget = self.slip.state.design, self.slip.state.budget
        if self.busy:
            self.notify("A test is already running.")
            return
        free = self.slip.lab.car_tested(design) is not None
        if not free:
            try:
                budget.spend(RUN_MONEY, RUN_HOURS)
            except NotEnough as exc:
                self.notify(str(exc), severity="warning")
                return
            self.slip.autosave()
        self.start_job(
            "Tunnel test", lambda p: self.slip.lab.run_car(design, p), lambda _: self._tested()
        )
        self.refresh_all()

    def _tested(self) -> None:
        tested = self.slip.lab.car_tested(self.slip.state.design)
        if tested:
            lines = why_result(tested, "Your car")
            self.query_one("#result", Static).update("[b]Why[/]\n" + plain("\n".join(lines)))
        self.refresh_all()

    def action_why(self) -> None:
        design = self.slip.state.design
        if self.slip.lab.car_tested(design) is None:
            self.notify("Test this car in the tunnel first (t).")
            return

        def show(out: tuple[AeroResult, FlowPicture | None]) -> None:
            if out[1] is not None:
                self.app.push_screen(ReportScreen(out[0], out[1], "Your race car"))

        self.start_job(
            "Writing the report",
            lambda p: self.slip.lab.run_car(design, p, need_picture=True),
            show,
        )

    def action_watch(self) -> None:
        d = self.slip.state.design
        self.app.push_screen(TunnelScreen(d.parts(), d.setup(), "Your race car"))

    def action_upgrades(self) -> None:
        state = self.slip.state
        rows = []
        for u in UPGRADES:
            level = state.upgrades.get(u.key, 0)
            cost = "finished" if level >= u.limit else money(u.cost(level))
            rows.append((u.key, f"{u.label} {level}/{u.limit}  {cost}  {u.help}"))

        def done(key: str | None) -> None:
            if key is None:
                return
            try:
                state.buy_upgrade(key)
            except NotEnough as exc:
                self.notify(str(exc), severity="warning")
            else:
                self.slip.autosave()
            self.refresh_all()

        self.app.push_screen(Pick(f"Upgrades (you have {money(state.budget.money)})", rows), done)


class TrackScreen(SlipScreen):
    """Grow or draw a track, then see your lap on it."""

    NAME = "Tracks"
    WHAT = "A race track from above. After a lap, colours show where the car is fast or slow."
    GUIDE = """
Tracks grow from a seed number: the same number always gives the same track. "Twist" sets how
many corners it has. Height above the sea makes the air thinner.

DRAW YOUR OWN: press d, click to drop points in driving order (at least 4), then press Enter.
Press Backspace to take back the last point.

Press Enter for a lap with your current race car. Press u to make this the track your
Garage uses.

You can also put track files (.json) in the tracks folder; see the README.
"""
    KEYS = [
        Binding("enter", "go", "Run lap"),
        *pair("N", "n", "seed", -1, 1, "New track"),
        *pair("left", "right", "twist", -0.1, 0.1, "Twist"),
        *pair("down", "up", "altitude", -200, 200, "Height"),
        Binding("d", "draw", "Draw my own"),
        Binding("backspace", "unpoint", "Take back", show=False),
        Binding("u", "use", "Use in garage"),
        Binding("s", "save", "Save"),
        Binding("o", "open", "Open saved"),
    ]
    DEFAULT_CSS = """
    TrackScreen #map { height: 2fr; }
    TrackScreen #speeds { height: 1fr; }
    """
    DRAW_BOX = (0.0, 0.0, 2.0, 1.0)

    def body(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="main"):
                yield FrameView(id="map")
                yield FrameView(id="speeds")
            with VerticalScroll(classes="side", can_focus=False):
                yield Static(id="facts")

    def on_mount(self) -> None:
        self.track = self.slip.track
        self.seed = self.track.seed if self.track.seed is not None else 1
        self.twist = 0.5
        self.lap: Lap | None = None
        self.drawing: list[tuple[float, float]] | None = None
        self.refresh_all()

    def on_resize(self) -> None:
        self.call_after_refresh(self.refresh_all)

    def refresh_all(self) -> None:
        view, plot = self.query_one("#map", FrameView), self.query_one("#speeds", FrameView)
        if view.size.width < 4:
            return
        if self.drawing is not None:
            self._show_drawing(view)
            return
        t, lap = self.track, self.lap
        speed = lap.speed if lap else None
        view.show(
            draw_track(t, view.size.width, view.size.height, speed=speed, palette=self.slip.palette)
        )
        series = []
        if lap:
            series = [Series(lap.distance[::4].tolist(), (lap.speed[::4] * 3.6).tolist(), ACCENT)]
        plot.show(chart(series, plot.size.width, plot.size.height, title="Speed, km/h",
                        x_label="metres round the lap"))  # fmt: skip
        text = (
            f"[b $accent]{plain(t.name)}[/]\nLength     {t.length / 1000:.2f} km\n"
            f"Corners    {t.corners}\nLongest straight {t.longest_straight:.0f} m\n"
            f"Height     {t.altitude:.0f} m (air {t.density:.2f} kg/m3)\n"
            f"Seed       {t.seed if t.seed is not None else 'hand made'}\n\n{plain(t.describe())}"
        )
        if lap:
            text += (
                f"\n\n[b]Lap {clock(lap.time)}[/]\nTop speed  {lap.top_speed * 3.6:.0f} km/h\n"
                f"Slowest    {lap.slowest * 3.6:.0f} km/h\n"
                f"Average    {lap.average_speed * 3.6:.0f} km/h"
            )
        self.query_one("#facts", Static).update(text)

    def _show_drawing(self, view: FrameView) -> None:
        points = self.drawing or []
        self.easel = Easel.fit(view.size.width, view.size.height, self.DRAW_BOX, 0.0)
        dots = Dots(self.easel.cols, self.easel.rows)
        if len(points) >= 2:
            dots.line(self.easel.dots(np.array(points)), (235, 238, 245), closed=len(points) > 2)
        frame = dots_to_frame(dots)
        for k, (x, y) in enumerate(self.easel.dots(np.array(points)) if points else []):
            frame.text(int(x // 2), int(y // 4), str((k + 1) % 10), COOL)
        view.show(frame)
        self.query_one("#facts", Static).update(
            f"[b $accent]Drawing[/]\n{len(points)} points so far.\n\nClick to add points in "
            "driving order.\nEnter when done (4 or more).\nBackspace takes one back.\n"
            "d cancels."
        )

    def on_click(self, event: events.Click) -> None:
        view = self.query_one("#map", FrameView)
        if self.drawing is not None and event.widget is view:
            offset = view.content_region.offset
            self.add_point(*self.easel.units(event.screen_x - offset.x, event.screen_y - offset.y))

    def add_point(self, x: float, y: float) -> None:
        if self.drawing is not None:
            self.drawing.append((x, y))
            self.refresh_all()

    def action_unpoint(self) -> None:
        if self.drawing:
            self.drawing.pop()
            self.refresh_all()

    def action_draw(self) -> None:
        self.drawing = [] if self.drawing is None else None
        self.refresh_all()

    def action_go(self) -> None:
        if self.drawing is not None:
            try:
                self.track = from_drawing("My track", np.array(self.drawing).reshape(-1, 2))
            except ValueError as exc:
                self.notify(str(exc).capitalize() + ".", severity="warning")
                return
            self.drawing, self.lap = None, None
        else:
            self.lap = simulate_lap(self.slip.my_spec(self.track.density), self.track)
        self.refresh_all()

    def _grow(self) -> None:
        self.track = generate(self.seed, twist=self.twist, altitude=self.track.altitude)
        self.lap, self.drawing = None, None
        self.refresh_all()

    def action_seed(self, step: int) -> None:
        self.seed = max(0, self.seed + step)
        self._grow()

    def action_twist(self, change: float) -> None:
        self.twist = round(min(1.0, max(0.0, self.twist + change)), 1)
        self._grow()

    def action_altitude(self, change: int) -> None:
        height = min(4000.0, max(0.0, self.track.altitude + change))
        self.track = replace(self.track, altitude=height)
        self.lap = None
        self.refresh_all()

    def action_use(self) -> None:
        self.slip.track = self.track
        self.notify(f"The garage now uses {self.track.name}.", markup=False)

    def action_save(self) -> None:
        def done(text: str | None) -> None:
            if text:
                self.track = replace(self.track, name=text.strip())
                self.slip.store.save_track(self.track)
                path = paths.tracks() / f"{files.safe_name(self.track.name)}.json"
                path.write_text(json.dumps(self.track.to_dict(), indent=1), encoding="utf-8")
                self.notify(f"Saved, with a copy you can share at {path}", markup=False)
                self.refresh_all()

        self.app.push_screen(
            Ask("Name this track", "A track with the same name will be replaced.",
                self.track.name, lambda t: None if t.strip() else "Type a name."), done,
        )  # fmt: skip

    def saved_tracks(self) -> dict[str, Track]:
        """Tracks from the database plus any files dropped in the tracks folder."""
        found = {t.name: t for t in self.slip.store.tracks()}
        for file in sorted(Path(paths.tracks()).glob("*.json")):
            try:
                track = load_file(file)
            except ValueError as exc:
                self.notify(str(exc), severity="warning", markup=False)
            else:
                found[track.name] = track
        return found

    def action_open(self) -> None:
        found = self.saved_tracks()
        if not found:
            self.notify("No saved tracks yet. Press s to save this one.")
            return

        def done(name: str | None) -> None:
            if name:
                self.track, self.lap, self.drawing = found[name], None, None
                self.refresh_all()

        rows = [(n, f"{n}  {t.length / 1000:.1f} km") for n, t in found.items()]
        self.app.push_screen(Pick("Open which track?", rows), done)


class CampaignScreen(SlipScreen):
    """Twelve challenges."""

    NAME = "Campaign"
    WHAT = "Twelve challenges, each teaching one idea. Stars show how well you did."
    GUIDE = """
Pick a challenge and press Enter. You go to the Garage with that challenge's rules. Turn the
dials, then press Enter there to hand in your car.

Each new star earns credits and wind tunnel hours. You can retry as often as you like and
only your best result counts.
"""
    KEYS = [Binding("enter", "play", "Play")]
    AUTO_FOCUS = "DataTable"
    DEFAULT_CSS = """
    CampaignScreen DataTable { width: 1fr; height: 1fr; }
    CampaignScreen .side { width: 52; }
    """

    def body(self) -> ComposeResult:
        with Horizontal():
            yield DataTable(cursor_type="row", zebra_stripes=True)
            with Vertical(classes="side"):
                yield Static(id="detail")
                yield FrameView(id="map")

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns("#", "Challenge", "Stars", "Best")
        self.reload()

    def on_screen_resume(self) -> None:
        self.reload()

    def reload(self) -> None:
        table = self.query_one(DataTable)
        if not table.columns:
            return
        row = table.cursor_row
        table.clear()
        for k, c in enumerate(CHALLENGES, 1):
            done = self.slip.state.campaign.get(c.id)
            best = "" if done is None or done["best"] is None else f"{done['best']:.2f}"
            table.add_row(str(k), c.title, stars(int(done["stars"]) if done else 0), best)
        table.move_cursor(row=row)
        total = self.slip.state.stars
        self.say(f"Twelve challenges, each teaching one idea. You have {total} of 36 stars.")
        self.show_detail()

    def show_detail(self) -> None:
        c = CHALLENGES[max(0, self.query_one(DataTable).cursor_row)]
        text = f"[b $accent]{plain(c.title)}[/]\n\n{plain(c.brief)}\n\n{plain(c.goal)}"
        for plan in c.tracks:
            t = plan.build()
            text += f"\n\n[b]{plain(t.name)}[/]  {t.length / 1000:.1f} km\n{plain(t.describe())}"
        self.query_one("#detail", Static).update(text)
        view = self.query_one("#map", FrameView)
        view.display = bool(c.tracks)
        if c.tracks and view.size.width > 20 and view.size.height > 4:
            view.show(draw_track(c.tracks[0].build(), view.size.width, view.size.height))

    def on_data_table_row_highlighted(self) -> None:
        self.show_detail()
        self.call_after_refresh(self.show_detail)

    def on_data_table_row_selected(self) -> None:
        self.action_play()

    def action_play(self) -> None:
        row = max(0, self.query_one(DataTable).cursor_row)
        self.app.push_screen(GarageScreen(CHALLENGES[row]))


class SeasonScreen(JobScreen):
    """Eight races against six rival teams."""

    NAME = "Season"
    WHAT = "Eight races against six rival teams. Points decide the championship."
    GUIDE = """
Before each race, visit the Garage (g): tune the car for the next track, buy upgrades and
spend tunnel hours. Then come back and race.

Every rival has its own idea of a good car, and they all improve as the season goes on.

Better finishes pay more credits. Slower finishes get more wind tunnel hours, so there is
always a way back.

TYRE STOPS: worn tyres lose grip, but a stop costs 21 seconds. "Best" lets your crew decide.
"""
    KEYS = [
        Binding("enter", "race", "Race!"),
        Binding("g", "garage", "Garage"),
        Binding("t", "stops", "Tyre stops"),
        Binding("i", "rivals", "Rivals", tooltip="What each team believes in"),
        Binding("n", "new", "New season"),
    ]
    DEFAULT_CSS = """
    SeasonScreen DataTable { width: 1fr; height: 1fr; }
    SeasonScreen #left { width: 1fr; height: 1fr; }
    SeasonScreen #next { height: auto; padding: 0 1; }
    SeasonScreen #map { height: 1fr; }
    """

    def body(self) -> ComposeResult:
        with Horizontal():
            with Vertical(id="left"):
                yield Static(id="next")
                yield FrameView(id="map")
            with Vertical(id="right", classes="main"):
                yield DataTable(id="table", cursor_type="none", zebra_stripes=True)
                yield DataTable(id="last", cursor_type="none", zebra_stripes=True)
                yield Static(id="status")

    def on_mount(self) -> None:
        self.stops: int | None = None
        self.query_one("#table", DataTable).add_columns("", "Team", "Points")
        self.query_one("#last", DataTable).add_columns("", "Team", "Driver", "Gap", "Stops")
        if self.slip.state.season is None:
            self.slip.state.season = season.new_season(self.slip.new_seed())
        self.reload()

    def on_screen_resume(self) -> None:
        if self.slip.state.season is not None:
            self.reload()

    def on_resize(self) -> None:
        self.call_after_refresh(self.draw_map)

    @property
    def data(self) -> dict[str, object]:
        data = self.slip.state.season
        assert data is not None
        return data

    def draw_map(self) -> None:
        view = self.query_one("#map", FrameView)
        if view.size.height > 4 and not season.finished(self.data):
            track = season.calendar(int(str(self.data["seed"])))[int(str(self.data["round"]))]
            view.show(draw_track(track, view.size.width, view.size.height))

    def reload(self) -> None:
        state, data = self.slip.state, self.data
        table, last = self.query_one("#table", DataTable), self.query_one("#last", DataTable)
        if not table.columns:
            return
        table.clear()
        order = season.standings(data)
        for k, (team, points) in enumerate(order, 1):
            name = state.team if team == "you" else team
            table.add_row(str(k), f"[b]{plain(name)} (you)[/]" if team == "you" else plain(name),
                          str(points))  # fmt: skip
        last.clear()
        results = data["results"]
        assert isinstance(results, list)
        for f in results[-1]["finishes"] if results else []:
            gap = "winner" if f["place"] == 1 else f"+{f['gap']:.1f} s"
            name = state.team if f["you"] else f["team"]
            last.add_row(str(f["place"]), plain(name), plain(f["driver"]), gap, str(f["stops"]))
        if season.finished(data):
            place = [t for t, _ in order].index("you") + 1
            text = f"[b $accent]Season over: you finished P{place}![/]\n" + (
                "Champion! Well driven." if place == 1 else "Press n for another go."
            )
        else:
            number = int(str(data["round"]))
            track = season.calendar(int(str(data["seed"])))[number]
            stops = "best" if self.stops is None else str(self.stops)
            text = (
                f"[b $accent]Race {number + 1} of {season.ROUNDS}: {plain(track.name)}[/]\n"
                f"{track.laps} laps of {track.length / 1000:.1f} km"
                f"{f', {track.altitude:.0f} m up' if track.altitude else ''}\n"
                f"{plain(track.describe())}\n\nTyre stops: {stops}\n"
                f"Credits {money(state.budget.money)}   Tunnel {state.budget.hours:g} hours"
            )
        self.query_one("#next", Static).update(text)
        self.draw_map()

    def action_race(self) -> None:
        if season.finished(self.data):
            self.notify("This season is over. Press n for a new one.")
            return
        report = season.run_race(self.slip.state, self.slip.aero, self.slip.rival_aero, self.stops)
        self.slip.autosave()
        self.status(
            f"You came P{report.your_place} at {report.track}. "
            f"Prize: {money(report.prize)} and {report.hours:g} tunnel hours."
        )
        self.reload()

    def action_garage(self) -> None:
        if not season.finished(self.data):
            data = self.data
            self.slip.track = season.calendar(int(str(data["seed"])))[int(str(data["round"]))]
        self.app.push_screen(GarageScreen())

    def action_stops(self) -> None:
        def done(value: str | None) -> None:
            if value is not None:
                self.stops = None if value == "best" else int(value)
                self.reload()

        rows = [("best", "Best: let the crew decide"), ("0", "No stops"), ("1", "One stop"),
                ("2", "Two stops"), ("3", "Three stops")]  # fmt: skip
        self.app.push_screen(Pick("How many tyre stops?", rows), done)

    def action_rivals(self) -> None:
        rows = [(s.team, f"{s.team} ({s.driver}): {s.motto}") for s in season.RIVALS]
        self.app.push_screen(Pick("The other teams", rows))

    def action_new(self) -> None:
        def done(answer: str | None) -> None:
            if answer == "yes":
                self.slip.state.season = season.new_season(self.slip.new_seed())
                self.slip.autosave()
                self.reload()

        self.app.push_screen(confirm("Start a new season? This one will be lost."), done)


class ChaseScreen(SlipScreen):
    """Hide in the other car's wake, then pull out and pass."""

    NAME = "Slipstream chase"
    WHAT = "You (orange) hunt the leader (blue). Hide behind for a tow, pull out for clean air."
    GUIDE = """
Right behind another car the air is already moving along with it.

  THE TOW     less drag for you, so you go faster on the straights
  DIRTY AIR   less downforce for you, so you have less grip in corners

So: tuck in on straights, move out for corners, and pull out to pass at the end of a straight.
The battery gives a short burst of extra power and slowly refills.

Be in front when the leader would have finished two laps.

Press w to see two cars nose to tail in the wind tunnel, and where the tow comes from.
"""
    KEYS = [
        Binding("t,up,down", "tuck", "Tuck in / pull out"),
        Binding("space", "boost", "Battery on/off"),
        Binding("p", "pause", "Pause"),
        Binding("n", "again", "Start again"),
        Binding("w", "wake", "See the wake"),
    ]
    DEFAULT_CSS = "ChaseScreen #strip { height: 5; }"

    def body(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="main"):
                yield FrameView(id="map")
                yield FrameView(id="strip")
            with Vertical(classes="side"):
                yield Static(id="facts")

    def on_mount(self) -> None:
        self.paused = False
        self.action_again()
        self.set_interval(1 / 20, self.tick)

    def action_again(self) -> None:
        track = self.slip.track
        you = self.slip.my_spec(track.density)
        # The leader's car is a close match for yours, so the tow decides it.
        leader: CarSpec = replace(you, power=you.power * 0.985, drag_area=you.drag_area * 1.01)
        self.chase = Chase(track, you, leader, laps=2)

    def tick(self) -> None:
        if self.paused or not self.is_current:
            return
        self.chase.tick(1 / 20)
        self.draw()

    def draw(self) -> None:
        c = self.chase
        view, strip = self.query_one("#map", FrameView), self.query_one("#strip", FrameView)
        if view.size.width < 10:
            return
        view.show(draw_track(
            c.track, view.size.width, view.size.height,
            markers=[(c.leader_distance, "◆", COOL), (c.your_distance, "●", ACCENT)],
        ))  # fmt: skip
        strip.show(self._strip(strip.size.width, strip.size.height))
        gap = c.current_gap
        where = f"{gap:.0f} m behind" if gap >= 0 else f"{-gap:.0f} m AHEAD"
        done = min(1.0, c.your_distance / (c.laps * c.track.length))
        self.query_one("#facts", Static).update(
            f"[b $accent]{plain(c.message)}[/]\n\nSpeed      {c.speed * 3.6:.0f} km/h\n"
            f"You are    {where}\nPosition   {'tucked in' if c.tucked else 'pulled out'}\n"
            f"Drag       {c.tow_now:.0%} of normal\nGrip air   {c.dirty_now:.0%} of normal\n"
            f"Battery    {bar(c.battery, 0, 1, 14)} {'ON' if c.boosting else 'off'}\n"
            f"Distance   {bar(done, 0, 1, 14)}\n[dim]{plain(c.track.name)}[/]"
        )

    def _strip(self, width: int, height: int) -> Frame:
        frame = Frame.blank(width, max(3, height))
        gap = self.chase.current_gap
        lead = min(width - 8, max(8, width - 12))
        you = int(min(width - 4, max(0, lead - gap / 100 * width)))
        lane = 1 if self.chase.tucked else 3
        for x in range(max(0, lead - width // 3), lead):
            if gap >= 0:
                strength = 1 - (lead - x) / (width / 3)
                frame.text(x, 1, "~" if (x + int(self.chase.time * 12)) % 3 else " ",
                           (60, int(80 + 100 * strength), int(110 + 140 * strength)))  # fmt: skip
        frame.text(lead, 1, "◢██▶", COOL)
        frame.text(you, min(lane, frame.height - 1), "◢██▶", ACCENT)
        return frame

    def action_tuck(self) -> None:
        self.chase.tucked = not self.chase.tucked

    def action_boost(self) -> None:
        self.chase.boosting = not self.chase.boosting

    def action_pause(self) -> None:
        self.paused = not self.paused

    def action_wake(self) -> None:
        parts, setup = tandem(self.slip.state.design, 0.6)
        self.app.push_screen(TunnelScreen(parts, setup, "Two cars nose to tail"))


class DailyScreen(JobScreen):
    """One new challenge every day."""

    NAME = "Daily challenge"
    WHAT = "One new challenge a day. The date picks it, so everyone gets the same one."
    GUIDE = """
The date is turned into a seed, which picks a track and a special rule. No internet needed.

Star limits come from letting the computer search for a good car first, so they are always
fair: three stars is within about half a second of what it found.

Only your best lap each day is kept.
"""
    KEYS = [Binding("enter", "play", "Play today's")]

    def body(self) -> ComposeResult:
        with Horizontal():
            with VerticalScroll(classes="main", can_focus=False):
                yield Static(id="today")
                yield Static(id="status")
            with Vertical(classes="side"):
                yield Static(id="history")

    def on_mount(self) -> None:
        self.day = self.slip.today()
        self.challenge: Challenge | None = None
        self.start_job(
            "Building today's challenge",
            lambda _: challenge_for(self.day, self.slip.rival_aero),
            self._ready,
        )
        self.show_history()

    def on_screen_resume(self) -> None:
        if hasattr(self, "day"):
            self.show_history()

    def show_history(self) -> None:
        rows = [f"{d}  {stars(s)}  {clock(v)}" for d, v, s in self.slip.store.daily_history()[:14]]
        self.query_one("#history", Static).update(
            "[b]Your days[/]\n" + ("\n".join(rows) or "None yet.")
        )

    def _ready(self, challenge: Challenge) -> None:
        self.challenge = challenge
        self.query_one("#today", Static).update(
            f"[b $accent]{self.day:%A %d %B %Y}[/]\n\n[b]{plain(challenge.title)}[/]\n"
            f"{plain(challenge.brief)}\n\n{plain(challenge.goal)}\n\nPress Enter to play."
        )

    def action_play(self) -> None:
        if self.challenge:
            self.app.push_screen(GarageScreen(self.challenge, daily=self.day))
