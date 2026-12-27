"""How fast can this car get round this track?

A "quasi-steady point mass" lap: the car is a single dot with grip. Three rules:

1. In a corner, the sideways force needed (m v^2 / r) cannot beat tyre grip, and
   grip grows with downforce:  mu (m g + 1/2 rho ClA v^2).
2. Speeding up is limited by engine power and by whatever grip the corner has left;
   drag always holds you back.
3. Slowing down is limited by grip. (Drag does not get credit for helping the
   brakes, so a draggier car can never be quicker by accident.)

Grip is shared between turning and speeding up in a straight-line trade: using 70 %
for turning leaves 30 % for the pedals. That is slightly cautious compared with the
textbook friction circle.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.race.car import CarSpec
from slipstream.race.track import Track
from slipstream.solver.jit import njit

Array = NDArray[Any]
G = 9.81
DRIVE_SHARE = 0.62  # share of the car's weight on the driven wheels
PIT_LOSS = 21.0  # seconds lost by one tyre stop


def corner_speed(spec: CarSpec, radius: float, density: float = 1.225) -> float:
    """Fastest steady speed round a corner (m/s); infinite if downforce wins outright."""
    if radius <= 0:
        raise ValueError("corner radius must be positive")
    aero = 0.5 * density * spec.downforce_area
    spare = spec.mass / radius - spec.grip * aero
    if spare <= 0:
        return float("inf")
    return float(np.sqrt(spec.grip * spec.mass * G / spare))


def top_speed(spec: CarSpec, density: float = 1.225) -> float:
    """Where engine power is all used up pushing air: P = 1/2 rho CdA v^3."""
    return float((2 * spec.power / (density * spec.drag_area)) ** (1 / 3))


@njit()
def _passes(
    cap2: Any, bend: Any, ds: float, mass: float, power: float, mu: float, kd: float, kl: float,
    start: int, drive: float,
) -> Any:  # fmt: skip
    """Forward (speeding up) and backward (braking) sweeps on v squared."""
    n = cap2.shape[0]
    w = cap2.copy()
    for k in range(2 * n):
        i = (start + k) % n
        j = (i + 1) % n
        v2 = w[i]
        grip = max(mu * (mass * 9.81 + kl * v2), 1e-9)
        used = min(mass * v2 * bend[i] / grip, 1.0)
        push = min(power / np.sqrt(v2), drive * grip * (1 - used)) - kd * v2
        nxt = max(v2 + 2 * ds * push / mass, 1.0)
        if nxt < w[j]:
            w[j] = nxt
    for k in range(2 * n):
        i = (start - k) % n
        j = (i - 1) % n
        v2 = w[i]
        grip = max(mu * (mass * 9.81 + kl * v2), 1e-9)
        used = min(mass * v2 * bend[i] / grip, 1.0)
        before = v2 + 2 * ds * grip * (1 - used) / mass
        if before < w[j]:
            w[j] = before
    return w


@dataclass(frozen=True)
class Lap:
    """One simulated lap."""

    time: float
    speed: Array
    distance: Array
    top_speed: float
    slowest: float

    @property
    def average_speed(self) -> float:
        return float(self.distance[-1] / self.time) if self.time else 0.0


def simulate_lap(spec: CarSpec, track: Track, density: float | None = None) -> Lap:
    """Best flying lap for this car on this track."""
    rho = track.density if density is None else density
    bend = np.abs(track.curvature)
    ds = track.step
    kd, kl = 0.5 * rho * spec.drag_area, 0.5 * rho * spec.downforce_area
    limit = top_speed(spec, rho) ** 2
    spare = spec.mass * bend - spec.grip * kl
    cap2 = np.full(len(bend), limit)
    tight = spare > 0
    cap2[tight] = np.minimum(limit, spec.grip * spec.mass * G / spare[tight])
    if kl < 0:
        # A car that lifts must keep some weight on its wheels even on the straights.
        cap2 = np.minimum(cap2, 0.95 * spec.mass * G / -kl)
    w = _passes(cap2, bend, ds, spec.mass, spec.power, spec.grip, kd, kl,
                int(np.argmin(cap2)), DRIVE_SHARE)  # fmt: skip
    v = np.sqrt(w)
    time = float((2 * ds / (v + np.roll(v, -1))).sum())
    return Lap(time, v, np.arange(1, len(v) + 1) * ds, float(v.max()), float(v.min()))


@dataclass(frozen=True)
class Stint:
    """A whole race: lap by lap, with fuel burning off and tyres wearing out."""

    lap_times: Array
    total: float
    stops: int
    fuel_start: float


def tyre_grip(age: Array | float, wear: float) -> Any:
    """Fraction of grip left on tyres this many laps old (a cliff appears when very old)."""
    age = np.asarray(age, dtype=float)
    return np.maximum(0.6, 1 - wear * age - 0.4 * wear * wear * age * age)


def simulate_race(spec: CarSpec, track: Track, laps: int | None = None, stops: int = 0) -> Stint:
    """Race distance with evenly spaced tyre stops.

    Lap time changes smoothly with fuel and tyre age, so we simulate a small grid of
    cases and read the laps in between from it.
    """
    laps = track.laps if laps is None else laps
    if laps < 1 or stops < 0 or stops >= laps:
        raise ValueError("need at least one lap, and fewer stops than laps")
    burn = spec.fuel_burn * track.length / 4000
    edges = np.linspace(0, laps, stops + 2).round().astype(int)
    age = np.concatenate([np.arange(b - a) for a, b in itertools.pairwise(edges)])
    fuel = burn * (laps - np.arange(laps))
    ages = np.unique(np.linspace(0, age.max(), 4)) if age.max() else np.array([0.0])
    fuels = np.array([fuel.min(), fuel.max()]) if laps > 1 else np.array([fuel[0]])
    grid = np.array([
        [simulate_lap(
            replace(spec, mass=spec.mass + f, grip=spec.grip * float(tyre_grip(a, spec.tyre_wear))),
            track).time for a in ages]
        for f in fuels
    ])  # fmt: skip
    by_fuel = [np.interp(age, ages, row) for row in grid]
    if len(fuels) > 1:
        t = (fuel - fuels[0]) / (fuels[1] - fuels[0])
        times = by_fuel[0] * (1 - t) + by_fuel[1] * t
    else:
        times = by_fuel[0]
    return Stint(times, float(times.sum() + stops * PIT_LOSS), stops, float(fuel[0]))


def best_strategy(spec: CarSpec, track: Track, most_stops: int = 3) -> Stint:
    """Try 0, 1, 2... stops and keep the quickest."""
    limit = min(most_stops, track.laps - 1)
    return min((simulate_race(spec, track, stops=s) for s in range(limit + 1)),
               key=lambda r: r.total)  # fmt: skip
