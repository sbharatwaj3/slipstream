"""Frames of coloured text, plus drawing with braille dots.

Each terminal character can hold 2 x 4 braille dots, so an 80 x 24 screen becomes a
160 x 96 dot picture. A ``Frame`` is a grid of characters with a foreground and a
background colour for each; the Textual widgets and the PNG exporter both read it.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]
RGB = tuple[int, int, int]

_BITS = np.array([[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]], dtype=np.uint32)
BRAILLE = 0x2800
HALF_BLOCK = ord("▀")


@dataclass
class Frame:
    """Characters (code points) with foreground and background colours, top row first."""

    chars: Array
    fg: Array
    bg: Array

    @classmethod
    def blank(cls, width: int, height: int, bg: RGB = (10, 13, 20)) -> Frame:
        width, height = max(1, width), max(1, height)
        return cls(
            np.full((height, width), ord(" "), dtype=np.uint32),
            np.full((height, width, 3), 220, dtype=np.uint8),
            np.broadcast_to(np.array(bg, dtype=np.uint8), (height, width, 3)).copy(),
        )

    @property
    def width(self) -> int:
        return int(self.chars.shape[1])

    @property
    def height(self) -> int:
        return int(self.chars.shape[0])

    def text(self, x: int, y: int, text: str, fg: RGB = (230, 233, 240)) -> None:
        """Write a label; anything off the edge is cut."""
        if not 0 <= y < self.height:
            return
        for i, ch in enumerate(text):
            if 0 <= x + i < self.width:
                self.chars[y, x + i] = ord(ch)
                self.fg[y, x + i] = fg

    def plain(self) -> str:
        return "\n".join("".join(map(chr, row)) for row in self.chars.tolist())


class Dots:
    """A dot canvas: draw in dot coordinates, (0, 0) at the top left."""

    def __init__(self, width: int, height: int) -> None:
        self.cols, self.rows = max(1, width), max(1, height)
        self.w, self.h = self.cols * 2, self.rows * 4
        self.on = np.zeros((self.h, self.w), dtype=bool)
        self.colour = np.zeros((self.rows, self.cols, 3), dtype=np.uint8)

    def plot(self, xs: Array, ys: Array, colour: RGB | Array = (255, 255, 255)) -> None:
        """Switch on dots. Points outside the canvas are ignored."""
        x = np.rint(np.nan_to_num(np.asarray(xs, dtype=float), nan=-9)).astype(np.int64)
        y = np.rint(np.nan_to_num(np.asarray(ys, dtype=float), nan=-9)).astype(np.int64)
        ok = (x >= 0) & (y >= 0) & (x < self.w) & (y < self.h)
        x, y = x[ok], y[ok]
        self.on[y, x] = True
        tint = np.asarray(colour, dtype=np.uint8)
        self.colour[y // 4, x // 2] = tint[ok] if tint.ndim == 2 else tint

    def line(self, points: Array | Sequence[tuple[float, float]], colour: RGB = (255, 255, 255),
             closed: bool = False) -> None:  # fmt: skip
        """Join points with straight dotted lines."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if closed and len(pts):
            pts = np.concatenate([pts, pts[:1]])
        if len(pts) == 1:
            self.plot(pts[:, 0], pts[:, 1], colour)
        xs, ys = [], []
        for (x0, y0), (x1, y1) in itertools.pairwise(pts):
            if not np.isfinite([x0, y0, x1, y1]).all():
                continue
            n = int(min(max(abs(x1 - x0), abs(y1 - y0)), 4000)) + 1
            xs.append(np.linspace(x0, x1, n + 1))
            ys.append(np.linspace(y0, y1, n + 1))
        if xs:
            self.plot(np.concatenate(xs), np.concatenate(ys), colour)

    def codes(self) -> Array:
        """Braille code point for every character cell."""
        blocks = self.on.reshape(self.rows, 4, self.cols, 2)
        bits: Array = np.einsum("aibj,ij->ab", blocks.astype(np.uint32), _BITS)
        return bits + BRAILLE

    def stamp(self, frame: Frame) -> None:
        """Draw onto a frame wherever there is at least one dot."""
        codes = self.codes()
        has = codes > BRAILLE
        frame.chars[has] = codes[has]
        frame.fg[has] = self.colour[has]


def dots_to_frame(dots: Dots, bg: RGB = (10, 13, 20)) -> Frame:
    frame = Frame.blank(dots.cols, dots.rows, bg)
    dots.stamp(frame)
    return frame


@dataclass(frozen=True)
class Series:
    """One line on a chart."""

    xs: Sequence[float]
    ys: Sequence[float]
    colour: RGB
    name: str = ""
    dots_only: bool = False


def _tidy(value: float) -> str:
    """A short number without 1e+03 style for everyday sizes."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def chart(
    series: Iterable[Series], width: int, height: int, *, title: str = "", x_label: str = "",
    y_label: str = "", bg: RGB = (10, 13, 20), zero_line: bool = False,
) -> Frame:  # fmt: skip
    """A labelled line chart drawn with braille."""
    width, height = max(24, width), max(7, height)
    frame = Frame.blank(width, height, bg)
    lines = [s for s in series if len(s.xs)]
    left, top, bottom = 9, 2, 2
    dots = Dots(width - left - 1, height - top - bottom)
    dim = (120, 128, 145)
    frame.text(left, 0, title, (235, 238, 245))
    if not lines:
        frame.text(left, height // 2, "nothing to plot yet", dim)
        return frame
    all_x = np.concatenate([np.asarray(s.xs, dtype=float) for s in lines])
    all_y = np.concatenate([np.asarray(s.ys, dtype=float) for s in lines])
    good = all_y[np.isfinite(all_y)]
    if not len(good):
        frame.text(left, height // 2, "no usable numbers", dim)
        return frame
    x0, x1 = float(np.nanmin(all_x)), float(np.nanmax(all_x))
    y0, y1 = float(good.min()), float(good.max())
    if zero_line:
        y0, y1 = min(y0, 0.0), max(y1, 0.0)
    if x1 - x0 < 1e-12:
        x0, x1 = x0 - 0.5, x1 + 0.5
    pad = (y1 - y0) * 0.06 or abs(y1) * 0.1 or 0.5
    y0, y1 = y0 - pad, y1 + pad

    def to_x(v: Array) -> Array:
        return np.asarray((v - x0) / (x1 - x0) * (dots.w - 1))

    def to_y(v: Array) -> Array:
        return np.asarray((y1 - v) / (y1 - y0) * (dots.h - 1))

    if zero_line and y0 < 0 < y1:
        xs = np.arange(0, dots.w, 3)
        dots.plot(xs, np.full(len(xs), to_y(np.array(0.0))), (70, 78, 95))
    for s in lines:
        px, py = to_x(np.asarray(s.xs, dtype=float)), to_y(np.asarray(s.ys, dtype=float))
        if s.dots_only:
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                dots.plot(px + dx, py + dy, s.colour)
        else:
            dots.line(np.column_stack([px, py]), s.colour)
    codes = dots.codes()
    region = (slice(top, top + dots.rows), slice(left, left + dots.cols))
    lit = codes > BRAILLE
    frame.chars[region][lit] = codes[lit]
    frame.fg[region][lit] = dots.colour[lit]
    for row in range(dots.rows):
        frame.text(left - 1, top + row, "│", dim)
    frame.text(left - 1, top + dots.rows, "└" + "─" * dots.cols, dim)
    for value, row in ((y1, 0), ((y0 + y1) / 2, dots.rows // 2), (y0, dots.rows - 1)):
        frame.text(0, top + row, f"{value:>7.3g}", dim)
    frame.text(left, height - 1, _tidy(x0), dim)
    end = _tidy(x1)
    frame.text(width - len(end) - 1, height - 1, end, dim)
    frame.text(left + max(6, (dots.cols - len(x_label)) // 2), height - 1, x_label, dim)
    frame.text(0, 1, y_label, dim)
    at = left + len(y_label) if len(y_label) >= left else left
    for s in lines:
        if s.name:
            frame.text(at + 1, 1, "● " + s.name, s.colour)
            at += len(s.name) + 4
    return frame
