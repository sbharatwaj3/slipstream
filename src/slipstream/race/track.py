"""Original race tracks: grown from a seed number or drawn by hand."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from slipstream.shapes.geometry import closed_spline, drop_repeats, is_simple

Array = NDArray[Any]
STEP = 4.0  # metres between lap-sim points
MIN_RADIUS = 12.0  # tightest corner the game allows, in metres

_FIRST = ("Copper", "Fennel", "Harrow", "Lantern", "Marrow", "Nettle", "Osprey", "Pebble",
          "Quarry", "Russet", "Saltbox", "Thistle", "Umber", "Willow", "Yarrow")  # fmt: skip
_SECOND = ("Bend", "Common", "Downs", "Fields", "Hollow", "Loop", "Mile", "Pass", "Reach",
           "Ridge", "Ring", "Run", "Sands", "Weir")  # fmt: skip


def air_density(altitude: float) -> float:
    """Air gets thinner as you climb (kg per cubic metre, standard atmosphere)."""
    height = min(max(altitude, 0.0), 9000.0)
    return float(1.225 * (1 - 2.25577e-5 * height) ** 4.2559)


@dataclass(frozen=True)
class Track:
    """A closed circuit. ``points`` are control points in metres."""

    name: str
    points: tuple[tuple[float, float], ...]
    altitude: float = 0.0
    laps: int = 20
    seed: int | None = None

    def __post_init__(self) -> None:
        if len(self.points) < 4:
            raise ValueError("a track needs at least 4 points")

    @cached_property
    def _line(self) -> tuple[Array, Array, float]:
        pts = drop_repeats(np.array(self.points, dtype=float), 1.0)
        if len(pts) < 4:
            raise ValueError("a track needs at least 4 separate points")
        loop = np.vstack([pts, pts[:1]])
        chord = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))])
        curve = CubicSpline(chord, loop, bc_type="periodic")
        fine = np.linspace(0, chord[-1], 4000)
        xy = curve(fine)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        length = float(s[-1])
        count = max(50, round(length / STEP))
        t = np.interp(np.arange(count) * length / count, s, fine)
        d1, d2 = curve(t, 1), curve(t, 2)
        bend = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(
            np.linalg.norm(d1, axis=1) ** 3, 1e-9
        )
        # Drivers cut corners a little, so the driven line is smoother than the drawing.
        kernel = np.hanning(9)
        kernel /= kernel.sum()
        bend = np.convolve(np.concatenate([bend[-4:], bend, bend[:4]]), kernel, "valid")
        return np.asarray(curve(t)), np.clip(bend, -1 / MIN_RADIUS, 1 / MIN_RADIUS), length

    @property
    def xy(self) -> Array:
        """Centre line, one point every few metres."""
        return self._line[0]

    @property
    def curvature(self) -> Array:
        """How sharply it bends at each point (1 / corner radius); positive is left."""
        return self._line[1]

    @property
    def length(self) -> float:
        return self._line[2]

    @property
    def step(self) -> float:
        return self.length / len(self.curvature)

    @property
    def density(self) -> float:
        return air_density(self.altitude)

    @property
    def corners(self) -> int:
        """Number of separate bends tighter than a 150 m radius."""
        tight = np.abs(self.curvature) > 1 / 150
        return int((tight & ~np.roll(tight, 1)).sum())

    @property
    def twistiness(self) -> float:
        """Share of the lap spent in real corners, 0 to 1."""
        return float((np.abs(self.curvature) > 1 / 200).mean())

    @property
    def longest_straight(self) -> float:
        flat = np.abs(self.curvature) < 1 / 500
        if flat.all():
            return self.length
        best = run = 0
        for f in np.concatenate([flat, flat]):
            run = run + 1 if f else 0
            best = max(best, run)
        return best * self.step

    def describe(self) -> str:
        """One plain line about what the track rewards."""
        if self.twistiness > 0.30:
            what = "Twisty: downforce matters more than top speed"
        elif self.twistiness < 0.18:
            what = "Fast and open: low drag matters most"
        else:
            what = "A mix of corners and straights: balance both"
        thin = "; thin air means less drag but less downforce" if self.altitude > 1200 else ""
        return f"{what}{thin}."

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "points": [list(p) for p in self.points],
            "altitude": self.altitude, "laps": self.laps, "seed": self.seed,
        }  # fmt: skip

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Track:
        seed = data.get("seed")
        return cls(
            name=str(data["name"]),
            points=tuple((float(x), float(y)) for x, y in data["points"]),
            altitude=float(data.get("altitude", 0.0)),
            laps=int(data.get("laps", 20)),
            seed=None if seed is None else int(seed),
        )


def generate(
    seed: int, *, twist: float = 0.5, length: float = 4200.0, altitude: float = 0.0,
    name: str | None = None, laps: int = 20,
) -> Track:  # fmt: skip
    """Grow a track from a seed. ``twist`` 0 is a fast sweep, 1 is a knot of corners."""
    rng = np.random.default_rng([seed, 20_011])
    twist = float(np.clip(twist, 0, 1))
    title = name or f"{_FIRST[rng.integers(len(_FIRST))]} {_SECOND[rng.integers(len(_SECOND))]}"
    count = int(11 + round(11 * twist))
    wobble = 0.42 + 0.16 * twist
    for _ in range(60):
        gaps = rng.uniform(0.5, 1.5, count)
        angle = 2 * np.pi * np.cumsum(gaps) / gaps.sum()
        radius = 1 + wobble * rng.uniform(-1, 1, count)
        stretch = rng.uniform(1.2, 2.0)
        xy = np.column_stack([stretch * radius * np.cos(angle), radius * np.sin(angle)])
        smooth = closed_spline(xy)
        if not is_simple(smooth):
            wobble *= 0.95
            continue
        around = np.linalg.norm(np.roll(smooth, -1, axis=0) - smooth, axis=1).sum()
        points = xy * length / around
        track = Track(
            title, tuple((round(float(x), 1), round(float(y), 1)) for x, y in points),
            altitude, laps, seed,
        )  # fmt: skip
        if is_simple(track.xy[::3]):
            return track
        wobble *= 0.95
    raise RuntimeError("could not grow a track from that seed")  # pragma: no cover


def from_drawing(name: str, points: Array, length: float = 4200.0, altitude: float = 0.0) -> Track:
    """Make a track from hand-drawn control points in any units."""
    pts = drop_repeats(np.asarray(points, dtype=float))
    if len(pts) < 4:
        raise ValueError("draw at least 4 points")
    if not is_simple(closed_spline(pts)):
        raise ValueError("the track crosses over itself; move a point")
    smooth = closed_spline(pts)
    around = float(np.linalg.norm(np.roll(smooth, -1, axis=0) - smooth, axis=1).sum())
    scaled = (pts - pts.mean(axis=0)) * length / around
    rough = Track(name, tuple((float(x), float(y)) for x, y in scaled))
    scaled *= length / rough.length  # the racing line is a slightly different curve
    return Track(name, tuple((round(float(x), 2), round(float(y), 2)) for x, y in scaled), altitude)


def load_file(path: Path) -> Track:
    """Read a track from a JSON file (see the README for the format)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        track = Track.from_dict(data)
        _ = track.length
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{Path(path).name} is not a usable track file: {exc}") from None
    return track
