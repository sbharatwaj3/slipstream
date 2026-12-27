"""Painting the tunnel: colour for the field, braille for smoke, lines and the body edge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from slipstream.solver import analysis, kernels
from slipstream.solver.tunnel import Tunnel
from slipstream.viz import colormaps
from slipstream.viz.canvas import HALF_BLOCK, Dots, Frame

Array = NDArray[Any]
View = Literal["speed", "pressure", "vorticity", "streamlines", "smoke"]
VIEWS: tuple[View, ...] = ("speed", "pressure", "vorticity", "streamlines", "smoke")


def explain(view: View, palette: str = "rainbow") -> str:
    """One plain sentence on what the colours mean."""
    low, high = colormaps.WORDS.get(palette, ("blue", "red"))
    neg, pos = ("blue", "red") if palette == "rainbow" else ("blue", "orange")
    if palette == "slate":
        neg = pos = "bright"
    return {
        "speed": f"{high} means fast air, {low} means slow air; the slow trail is the wake",
        "pressure": f"{pos} means air is pushing hard, {neg} means it is sucking",
        "vorticity": f"{pos} and {neg} are air spinning opposite ways; swirls behind are drag",
        "streamlines": f"the lines are paths the air follows; {high} background is fast air",
        "smoke": "white dots are smoke carried by the air, just like in a real tunnel",
    }[view].capitalize()


@dataclass
class Smoke:
    """Smoke puffs released from a row of nozzles near the inlet."""

    nx: int
    ny: int
    nozzles: int = 26
    capacity: int = 6000

    def __post_init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.px = np.zeros(self.capacity)
        self.py = np.zeros(self.capacity)
        self.age = np.full(self.capacity, -1, dtype=np.int64)
        self._next = 0

    def advance(self, ux: Array, uy: Array, solid: Array, steps: float) -> None:
        """Move every puff, then release a new one from each nozzle."""
        speed = max(float(ux[:, 1].mean()), 1e-6)
        releases = int(np.clip(round(steps * speed / 1.5), 1, 12))
        kernels.advect(
            self.px, self.py, self.age, ux, uy, solid, float(steps), max(1, int(steps * speed) + 1)
        )
        rows = (np.arange(self.nozzles) + 0.5) * self.ny / self.nozzles
        for r in range(releases):
            slots = (self._next + np.arange(self.nozzles)) % self.capacity
            self._next = int((self._next + self.nozzles) % self.capacity)
            self.px[slots] = 1.0 + r * steps * speed / releases
            self.py[slots] = rows
            self.age[slots] = 0

    @property
    def alive(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = self.age >= 0
        return out


@dataclass(frozen=True)
class Window:
    """Which part of the tunnel is on screen: centre (fractions) and zoom."""

    cx: float = 0.5
    cy: float = 0.5
    zoom: float = 1.0


@dataclass(frozen=True)
class Mapping:
    """Converts between grid cells and braille dots."""

    x0: float
    y0: float
    scale: float
    cols: int
    rows: int
    ny: int

    def to_dots(self, x: Array, y: Array) -> tuple[Array, Array]:
        return (x - self.x0) * self.scale, self.rows * 4 - 1 - (y - self.y0) * self.scale

    def to_grid(self, col: float, row: float) -> tuple[float, float]:
        """Grid position under a character cell."""
        return (
            self.x0 + (col * 2 + 0.5) / self.scale,
            self.y0 + (self.rows * 4 - 1 - (row * 4 + 1.5)) / self.scale,
        )


def fit(nx: int, ny: int, cols: int, rows: int, window: Window = Window()) -> Mapping:
    """Largest picture that fits the space without squashing the shape."""
    cols, rows = max(2, cols), max(2, rows)
    scale = min(cols * 2 / nx, rows * 4 / ny) * window.zoom
    vis_x, vis_y = min(nx, cols * 2 / scale), min(ny, rows * 4 / scale)
    x0 = float(np.clip(window.cx * nx - vis_x / 2, 0, nx - vis_x))
    y0 = float(np.clip(window.cy * ny - vis_y / 2, 0, ny - vis_y))
    used_cols = min(cols, max(1, int(np.ceil(vis_x * scale / 2 - 1e-6))))
    used_rows = min(rows, max(1, int(np.ceil(vis_y * scale / 4 - 1e-6))))
    return Mapping(x0, y0, scale, used_cols, used_rows, ny)


def render_flow(
    rho: Array, ux: Array, uy: Array, solid: Array, u0: float, view: View, cols: int, rows: int,
    *, palette: str = "rainbow", smoke: Smoke | None = None, window: Window = Window(),
    highlight: Array | None = None,
) -> Frame:  # fmt: skip
    """Draw one picture of the flow."""
    ny, nx = ux.shape
    m = fit(nx, ny, cols, rows, window)
    # Two colour samples per character: top half and bottom half.
    gx = np.clip(m.x0 + (np.arange(m.cols) * 2 + 0.5) / m.scale, 0, nx - 1).astype(np.intp)
    gy = m.y0 + (m.rows * 4 - 1 - (np.arange(m.rows * 2) * 2 + 0.5)) / m.scale
    gy = np.clip(gy, 0, ny - 1).astype(np.intp)
    pick: Any = np.ix_(gy, gx)
    seq = colormaps.sequential(palette)
    if view == "pressure":
        cp = (rho[pick] - 1) / 3 / (0.5 * u0 * u0)
        rgb = colormaps.colourise(cp, -1.6, 1.6, colormaps.diverging(palette))
    elif view == "vorticity":
        w = analysis.vorticity(ux, uy)[pick] * ny / u0 / 14
        w = np.sign(w) * np.maximum(np.abs(w) - 0.02, 0)  # hide spin too faint to matter
        rgb = colormaps.colourise(np.sign(w) * np.abs(w) ** 0.6, -1, 1,
                                  colormaps.diverging(palette))  # fmt: skip
    else:
        speed = np.hypot(ux[pick], uy[pick]) / u0
        rgb = colormaps.colourise(speed, 0.0, 1.6, seq)
        if view == "smoke":
            rgb = (rgb * 0.33).astype(np.uint8)
        elif view == "streamlines":
            rgb = (rgb * 0.55).astype(np.uint8)
    body = solid[pick]
    rgb[body] = (58, 62, 72)
    if highlight is not None:
        rgb[highlight[pick]] = (120, 90, 30)
    frame = Frame(
        np.full((m.rows, m.cols), HALF_BLOCK, dtype=np.uint32), rgb[0::2].copy(), rgb[1::2].copy()
    )
    dots = Dots(m.cols, m.rows)
    if view == "streamlines":
        _draw_streamlines(dots, m, ux, uy, solid)
    if smoke is not None and view == "smoke":
        live = smoke.alive
        dots.plot(*m.to_dots(smoke.px[live], smoke.py[live]), (236, 240, 248))
    _draw_edges(dots, m, solid)
    codes = dots.codes()
    has = codes > 0x2800
    if has.any():
        mean = ((frame.fg[has].astype(np.uint16) + frame.bg[has]) // 2).astype(np.uint8)
        frame.bg[has] = mean
        frame.chars[has] = codes[has]
        frame.fg[has] = dots.colour[has]
    return frame


def _draw_edges(dots: Dots, m: Mapping, solid: Array) -> None:
    s = solid.astype(bool)
    padded = np.pad(s, 1, constant_values=False)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    ys, xs = np.nonzero(s & ~inner)
    if len(xs):
        dots.plot(*m.to_dots(xs.astype(float), ys.astype(float)), (245, 246, 250))


def _draw_streamlines(dots: Dots, m: Mapping, ux: Array, uy: Array, solid: Array) -> None:
    ny, nx = ux.shape
    count = max(6, ny // 9)
    seed_y = (np.arange(count) + 0.5) * ny / count
    seed_x = np.full(count, 1.0)
    # Extra seeds behind the body so trapped eddies show up as loops.
    if solid.any():
        cols = np.nonzero(solid.any(axis=0))[0]
        rows = np.nonzero(solid.any(axis=1))[0]
        tail = min(nx - 2, int(cols[-1]) + 6)
        extra = np.linspace(rows[0], rows[-1], 5)
        seed_x = np.concatenate([seed_x, np.full(5, float(tail))])
        seed_y = np.concatenate([seed_y, extra])
    steps = int(nx * 1.4)
    out = np.empty((len(seed_x), steps, 2))
    kernels.trace_lines(seed_x, seed_y, ux, uy, solid, out, steps, 1.0)
    pts = out.reshape(-1, 2)
    pts = pts[np.isfinite(pts[:, 0])]
    dots.plot(*m.to_dots(pts[:, 0], pts[:, 1]), (225, 232, 245))


def render_tunnel(
    tunnel: Tunnel, view: View, cols: int, rows: int, *, palette: str = "rainbow",
    smoke: Smoke | None = None, window: Window = Window(),
) -> Frame:  # fmt: skip
    """Draw the tunnel as it is right now."""
    rho, ux, uy = tunnel.fields()
    return render_flow(rho, ux, uy, tunnel.solid, tunnel.config.speed_scale, view, cols, rows,
                       palette=palette, smoke=smoke, window=window)  # fmt: skip
