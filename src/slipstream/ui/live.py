"""A widget with a real wind tunnel running inside it."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from textual.message import Message

from slipstream.shapes.scene import Setup, rasterise
from slipstream.shapes.shape import Part
from slipstream.solver import Tunnel, analysis
from slipstream.solver.tunnel import SolverDiverged
from slipstream.ui.frameview import FrameView
from slipstream.viz.flow import Smoke, View, Window, fit, render_tunnel

FRAME_TIME = 1 / 30
SOLVE_BUDGET = 0.018  # seconds of solving per picture, so keys stay snappy


class LiveTunnel(FrameView):
    """Steps the solver and redraws about 30 times a second."""

    class Unstable(Message):
        """The flow blew up and was restarted with thicker air."""

        def __init__(self, reynolds: float) -> None:
            super().__init__()
            self.reynolds = reynolds

    class Updated(Message):
        """Posted a few times a second so side panels can refresh."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tunnel: Tunnel | None = None
        self.setup = Setup()
        self.parts: list[Part] = []
        self.view_mode: View = "speed"
        self.palette = "rainbow"
        self.zoom = Window()
        self.paused = False
        self.steps_per_frame = 10
        self.frames = 0
        self._smoke = Smoke(self.setup.nx, self.setup.ny)

    def on_mount(self) -> None:
        self.set_interval(FRAME_TIME, self._tick)

    # ---- controls -------------------------------------------------------------

    def load(self, parts: Sequence[Part], setup: Setup, *, keep_air: bool = False) -> None:
        """Put new parts in. ``keep_air`` swaps the body without restarting the flow."""
        self.parts, new = list(parts), setup
        body = rasterise(self.parts, new)
        old = self.setup
        self.setup = new
        same_grid = (old.nx, old.ny) == (new.nx, new.ny)
        if keep_air and self.tunnel is not None and same_grid:
            cfg = new.tunnel_config()
            self.tunnel.set_config(
                reynolds=cfg.reynolds, model=cfg.model, floor=cfg.floor, length=cfg.length
            )
            self.tunnel.set_body(body)
        else:
            self.tunnel = Tunnel(new.tunnel_config(), body)
            self._smoke = Smoke(new.nx, new.ny)
        self.draw()

    def advance(self, steps: int) -> None:
        """Step the air on by hand and redraw."""
        tunnel = self.tunnel
        if tunnel is None:
            return
        try:
            tunnel.step(steps)
        except SolverDiverged:
            from dataclasses import replace

            calmer = replace(self.setup, reynolds=max(200.0, self.setup.reynolds / 2), model="mrt")
            self.load(self.parts, calmer)
            self.post_message(self.Unstable(calmer.reynolds))
            return
        if self.view_mode == "smoke":
            _, ux, uy = tunnel.fields()
            self._smoke.advance(ux, uy, tunnel.solid, steps)
        self.draw()

    def draw(self) -> None:
        if self.tunnel is None or self.size.width < 2 or self.size.height < 2:
            return
        self.show(
            render_tunnel(
                self.tunnel, self.view_mode, self.size.width, self.size.height,
                palette=self.palette, smoke=self._smoke, window=self.zoom,
            )
        )  # fmt: skip

    def on_resize(self) -> None:
        self.draw()

    def _tick(self) -> None:
        if self.paused or self.tunnel is None or not self.screen.is_current:
            return
        start = time.perf_counter()
        self.advance(self.steps_per_frame)
        took = time.perf_counter() - start
        self.frames += 1
        # Aim for a steady picture rate whatever the computer.
        if took > SOLVE_BUDGET * 1.4:
            self.steps_per_frame = max(1, int(self.steps_per_frame * 0.7))
        elif took < SOLVE_BUDGET * 0.8:
            self.steps_per_frame = min(40, self.steps_per_frame + 1)
        if self.frames % 6 == 0:
            self.post_message(self.Updated())

    # ---- reading --------------------------------------------------------------

    def recent(self, samples: int = 1500) -> tuple[float, float]:
        """Drag and lift averaged over the last stretch of time."""
        if self.tunnel is None or not self.tunnel.drag_history:
            return 0.0, 0.0
        return (
            float(np.mean(self.tunnel.drag_history[-samples:])),
            float(np.mean(self.tunnel.lift_history[-samples:])),
        )

    @property
    def settled(self) -> float:
        """0 to 1: how much of the start-up gust has blown away."""
        if self.tunnel is None:
            return 0.0
        return min(1.0, self.tunnel.steps * self.setup.u0 / self.setup.nx)

    def probe(self, col: int, row: int) -> str | None:
        """Describe the air under a character on screen."""
        if self.tunnel is None:
            return None
        nx, ny = self.setup.nx, self.setup.ny
        spot = fit(nx, ny, self.size.width, self.size.height, self.zoom)
        if col >= spot.cols or row >= spot.rows:
            return None
        x, y = (int(v) for v in spot.to_grid(col, row))
        x, y = min(max(x, 0), nx - 1), min(max(y, 0), ny - 1)
        if self.tunnel.solid[y, x]:
            return (
                f"That is solid: the {self.tunnel.body.names[self.tunnel.body.labels[y, x] - 1]}."
            )
        rho, ux, uy = self.tunnel.fields()
        speed = float(np.hypot(ux[y, x], uy[y, x])) / self.setup.u0
        cp = float(analysis.pressure_coefficient(rho, self.setup.u0)[y, x])
        feel = "pushing" if cp > 0.1 else "sucking" if cp < -0.1 else "neutral"
        way = ", flowing backwards" if ux[y, x] < 0 else ""
        return f"Air here moves at {speed:.0%} of tunnel speed{way}; pressure {cp:+.2f} ({feel})."
