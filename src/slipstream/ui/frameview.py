"""A widget that shows a coloured Frame quickly."""

from __future__ import annotations

from typing import Any

import numpy as np
from rich.color import Color
from rich.segment import Segment
from rich.style import Style
from textual.geometry import Size
from textual.strip import Strip
from textual.widget import Widget

from slipstream.viz.canvas import Frame

_STYLES: dict[int, Style] = {}


def _style(key: int) -> Style:
    style = _STYLES.get(key)
    if style is None:
        if len(_STYLES) > 60_000:
            _STYLES.clear()
        fg, bg = key >> 24, key & 0xFFFFFF
        style = Style(
            color=Color.from_rgb(fg >> 16, (fg >> 8) & 255, fg & 255),
            bgcolor=Color.from_rgb(bg >> 16, (bg >> 8) & 255, bg & 255),
        )
        _STYLES[key] = style
    return style


def frame_strips(frame: Frame) -> list[Strip]:
    """Turn a frame into Textual strips, merging neighbours that share colours."""
    shift = np.array([1 << 16, 1 << 8, 1], dtype=np.int64)
    fg = frame.fg.astype(np.int64) @ shift
    bg = frame.bg.astype(np.int64) @ shift
    chars = np.array(frame.chars, dtype=np.uint32)
    # A half block of one colour is just a filled cell; so is a blank braille cell.
    chars[(chars == 0x2580) & (fg == bg)] = 32
    fg = np.where(chars == 32, bg, fg)
    keys = (fg << 24) | bg
    width = frame.width
    strips = []
    for y in range(frame.height):
        row = keys[y]
        cuts = [0, *(np.flatnonzero(row[1:] != row[:-1]) + 1).tolist(), width]
        text = chars[y].tobytes().decode("utf-32-le")
        starts = row[cuts[:-1]].tolist()
        segments = [
            Segment(text[a:b], _style(k))
            for a, b, k in zip(cuts[:-1], cuts[1:], starts, strict=True)
        ]
        strips.append(Strip(segments, width))
    return strips


class FrameView(Widget):
    """Shows a Frame. Call ``show`` with a new one to repaint."""

    DEFAULT_CSS = """
    FrameView { width: 1fr; height: 1fr; }
    """

    def __init__(self, frame: Frame | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.frame = frame
        self._strips = frame_strips(frame) if frame is not None else []

    def show(self, frame: Frame) -> None:
        self.frame = frame
        self._strips = frame_strips(frame)
        self.refresh()

    def render_line(self, y: int) -> Strip:
        width = self.size.width
        if y < len(self._strips):
            return self._strips[y].adjust_cell_length(width, self.rich_style)
        return Strip.blank(width, self.rich_style)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        return self.frame.height if self.frame is not None else 1
