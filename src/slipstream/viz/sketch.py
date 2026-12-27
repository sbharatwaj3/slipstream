"""Line drawings of shapes, cars and tracks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.race.car import CarDesign
from slipstream.race.track import Track
from slipstream.shapes.shape import Shape
from slipstream.viz import colormaps
from slipstream.viz.canvas import RGB, Dots, Frame, dots_to_frame

Array = NDArray[Any]
INK: RGB = (235, 238, 245)
DIM: RGB = (80, 88, 105)
ACCENT: RGB = (255, 176, 46)
COOL: RGB = (90, 190, 255)


@dataclass(frozen=True)
class Easel:
    """Maps drawing units to braille dots, keeping proportions true."""

    x0: float
    y1: float
    scale: float
    cols: int
    rows: int

    @classmethod
    def fit(
        cls, cols: int, rows: int, box: tuple[float, float, float, float], pad: float = 0.04
    ) -> Easel:
        """``box`` is (left, bottom, right, top) in drawing units."""
        cols, rows = max(4, cols), max(2, rows)
        left, bottom, right, top = box
        w, h = max(right - left, 1e-9) * (1 + 2 * pad), max(top - bottom, 1e-9) * (1 + 2 * pad)
        scale = min((cols * 2 - 1) / w, (rows * 4 - 1) / h)
        cx, cy = (left + right) / 2, (bottom + top) / 2
        return cls(cx - cols / scale, cy + rows * 2 / scale, scale, cols, rows)

    def dots(self, xy: Array) -> Array:
        p = np.asarray(xy, dtype=float).reshape(-1, 2)
        return np.column_stack([(p[:, 0] - self.x0) * self.scale, (self.y1 - p[:, 1]) * self.scale])

    def units(self, col: float, row: float) -> tuple[float, float]:
        """Drawing position at the middle of a character cell."""
        return (
            self.x0 + (col * 2 + 1) / self.scale,
            self.y1 - (row * 4 + 2) / self.scale,
        )


DESIGN_BOX = (-0.12, -0.12, 1.12, 0.52)


def shape_easel(shape: Shape, cols: int, rows: int) -> Easel:
    """A steady view for editing, growing only when the shape is tall."""
    left, bottom, right, top = DESIGN_BOX
    if len(shape.points) >= 3:
        edge = shape.outline()
        top = max(top, float(edge[:, 1].max()) + 0.08)
        bottom = min(bottom, float(edge[:, 1].min()) - 0.08)
        left = min(left, float(edge[:, 0].min()) - 0.05)
        right = max(right, float(edge[:, 0].max()) + 0.05)
    return Easel.fit(cols, rows, (left, bottom, right, top), 0.0)


def draw_shape(
    shape: Shape, cols: int, rows: int, *, selected: int | None = None, easel: Easel | None = None
) -> Frame:
    """The designer view: outline, control points and a baseline."""
    e = easel or shape_easel(shape, cols, rows)
    dots = Dots(e.cols, e.rows)
    base = e.dots(np.array([[0.0, 0.0]]))[0, 1]
    xs = np.arange(0, dots.w, 4)
    dots.plot(xs, np.full(len(xs), base), DIM)
    if len(shape.points) >= 2:
        dots.line(e.dots(shape.outline()), INK, closed=len(shape.points) >= 3)
    for wheel in shape.wheels:
        dots.line(e.dots(wheel.outline()), COOL, closed=True)
    frame = dots_to_frame(dots)
    if len(shape.points) <= 60:
        for k, (x, y) in enumerate(e.dots(shape.array)):
            col, row = int(x // 2), int(y // 4)
            if 0 <= col < frame.width and 0 <= row < frame.height:
                chosen = k == selected
                frame.chars[row, col] = ord("◆" if chosen else "●")
                frame.fg[row, col] = ACCENT if chosen else COOL
    return frame


def draw_car(design: CarDesign, cols: int, rows: int, colour: RGB = INK) -> Frame:
    """Side view of the race car with ghost wheels and the road."""
    road = -design.ride_height
    e = Easel.fit(cols, rows, (-0.03, road - 0.02, 1.06, 0.36), 0.01)
    dots = Dots(e.cols, e.rows)
    for wheel in design.wheels():
        dots.line(e.dots(wheel.outline()), DIM, closed=True)
        hub = np.array([[wheel.x, wheel.y]])
        at = e.dots(hub)
        dots.plot(at[:, 0], at[:, 1], DIM)
    for part in design.parts():
        dots.line(e.dots(part.outline), ACCENT if "wing" in part.name else colour, closed=True)
    y = e.dots(np.array([[0, road]]))[0, 1]
    dots.plot(np.arange(dots.w), np.full(dots.w, y), DIM)
    return dots_to_frame(dots)


def draw_track(
    track: Track, cols: int, rows: int, *, speed: Array | None = None, palette: str = "rainbow",
    markers: Sequence[tuple[float, str, RGB]] = (), points: bool = False,
) -> Frame:  # fmt: skip
    """Map of a track. With ``speed`` the line is coloured slow to fast."""
    xy = track.xy
    box = (*xy.min(axis=0), *xy.max(axis=0))
    e = Easel.fit(cols, rows, (float(box[0]), float(box[1]), float(box[2]), float(box[3])))
    dots = Dots(e.cols, e.rows)
    p = e.dots(xy)
    if speed is None:
        dots.line(p, INK, closed=True)
    else:
        rgb = colormaps.colourise(
            speed, float(speed.min()), float(speed.max()), colormaps.sequential(palette)
        )
        loop = np.vstack([p, p[:1]])
        for t in np.linspace(0, 1, 5):
            q = loop[:-1] * (1 - t) + loop[1:] * t
            for off in (0, 1):
                dots.plot(q[:, 0], q[:, 1] + off, rgb)
    frame = dots_to_frame(dots)
    if points:
        for x, y in e.dots(np.array(track.points)):
            frame.text(int(x // 2), int(y // 4), "●", COOL)
    marks = [(0.0, "▮", (255, 255, 255)), *markers]
    for distance, text, colour in marks:
        x, y = p[int(distance / track.step) % len(p)]
        frame.text(int(x // 2), int(y // 4), text, colour)
    return frame
