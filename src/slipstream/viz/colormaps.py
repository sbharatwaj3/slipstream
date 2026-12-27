"""Colour scales. Each is a 256 x 3 table of RGB bytes.

The "rainbow" scale matches the tutorial (red = fast, blue = slow). The others are
safe for colour-blind players: they always go steadily from dark to light, or use
blue against orange, so brightness alone tells the story.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

_STOPS: dict[str, list[str]] = {
    # name: colours from low to high
    "rainbow": ["10204f", "1f4fd8", "1fa8e0", "2fc98f", "a5d83a", "f5c227", "f0762b", "d92626"],
    "ember": ["080512", "3b0f56", "7c1d6d", "bb3654", "ec6a35", "fbb61a", "fcfda4"],
    "meadow": ["35105c", "3b528b", "21908c", "5dc863", "fde725"],
    "harbour": ["00204c", "31446b", "666970", "958f78", "cbba69", "ffe945"],
    "slate": ["0a0c10", "4a5058", "9aa0a8", "f2f4f7"],
}
_DIVERGING: dict[str, list[str]] = {
    "bluered": ["2f7bff", "1d3f94", "0d1220", "8f1f24", "ff5a4a"],
    "blueorange": ["4aa8ff", "1f4f8a", "0d1220", "9a5410", "ffb02e"],
    "mono": ["f2f4f7", "6a7078", "0a0c10", "6a7078", "f2f4f7"],
}
DESCRIPTIONS = {
    "rainbow": "Blue is slow, green is middling, red is fast. Matches the tutorial.",
    "ember": "Dark purple is slow, bright yellow is fast. Colour-blind safe.",
    "meadow": "Purple is slow, yellow is fast. Colour-blind safe.",
    "harbour": "Navy is slow, yellow is fast. Designed for red-green colour blindness.",
    "slate": "Black is slow, white is fast. No colour needed at all.",
}
NAMES = tuple(_STOPS)
WORDS = {
    "rainbow": ("blue", "red"),
    "ember": ("dark purple", "bright yellow"),
    "meadow": ("purple", "yellow"),
    "harbour": ("navy", "yellow"),
    "slate": ("black", "white"),
}


def _table(stops: list[str]) -> Array:
    rgb = np.array([[int(s[i : i + 2], 16) for i in (0, 2, 4)] for s in stops], dtype=float)
    at = np.linspace(0, len(stops) - 1, 256)
    cols = [np.interp(at, np.arange(len(stops)), rgb[:, c]) for c in range(3)]
    return np.rint(np.column_stack(cols)).astype(np.uint8)


_TABLES = {name: _table(stops) for name, stops in _STOPS.items()}
_DIV_TABLES = {name: _table(stops) for name, stops in _DIVERGING.items()}


def sequential(name: str) -> Array:
    """Low-to-high table; unknown names fall back to the default."""
    return _TABLES.get(name, _TABLES["rainbow"])


def diverging(name: str) -> Array:
    """Negative / zero / positive table that suits the chosen main scale."""
    partner = {"rainbow": "bluered", "slate": "mono"}.get(name, "blueorange")
    return _DIV_TABLES[partner]


def colourise(values: Array, low: float, high: float, table: Array, levels: int = 48) -> Array:
    """Map numbers to RGB. Few colour levels keeps terminal output small and quick."""
    span = high - low or 1.0
    t = np.nan_to_num(np.clip((values - low) / span, 0, 1))
    index = np.rint(np.rint(t * (levels - 1)) * (255 / (levels - 1))).astype(np.intp)
    out: Array = table[index]
    return out


def luminance(rgb: Array) -> Array:
    """Perceived brightness from 0 to 1."""
    c = np.asarray(rgb, dtype=float) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    out: Array = lin @ np.array([0.2126, 0.7152, 0.0722])
    return out
