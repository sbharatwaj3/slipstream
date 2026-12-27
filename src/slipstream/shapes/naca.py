"""Airfoils from NACA 4-digit codes, e.g. 2412.

First digit: how curved (percent). Second: where the curve peaks (tenths).
Last two: how thick (percent of length).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes.geometry import is_simple

Array = NDArray[Any]


def parse(code: str) -> tuple[float, float, float]:
    """Split a code into camber, camber position and thickness (fractions of chord)."""
    digits = code.strip().upper().removeprefix("NACA").strip()
    if len(digits) != 4 or not digits.isascii() or not digits.isdigit():
        raise ValueError("a NACA code is 4 digits, like 2412")
    thickness = int(digits[2:]) / 100
    if thickness <= 0:
        raise ValueError("the last two digits are thickness and cannot be 00")
    camber, position = int(digits[0]) / 100, int(digits[1]) / 10
    if camber > 0 and position == 0:
        raise ValueError("a curved airfoil needs a second digit from 1 to 9")
    return camber, position, thickness


def naca4(code: str, points: int = 40) -> Array:
    """Outline of the airfoil, anticlockwise from the tail, nose at x = 0, tail at x = 1."""
    m, p, t = parse(code)
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, points + 1)))
    # The last coefficient is -0.1036 (not -0.1015) so the tail closes to a point.
    half = 5 * t * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )  # fmt: skip
    half[-1] = 0.0
    camber, slope = np.zeros_like(x), np.zeros_like(x)
    if m > 0:
        front = x < p
        camber = np.where(
            front, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2)
        )
        slope = np.where(front, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    theta = np.arctan(slope)
    outline = _join(
        np.column_stack([x - half * np.sin(theta), camber + half * np.cos(theta)]),
        np.column_stack([x + half * np.sin(theta), camber - half * np.cos(theta)]),
    )
    if not is_simple(outline):
        # Extreme codes fold over themselves; stacking thickness straight up never does.
        outline = _join(np.column_stack([x, camber + half]), np.column_stack([x, camber - half]))
    return outline


def _join(upper: Array, lower: Array) -> Array:
    """Tail -> over the top -> nose -> along the bottom, without repeating nose or tail."""
    return np.concatenate([upper[::-1], lower[1:-1]])
