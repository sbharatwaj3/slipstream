"""Try one shape at many angles and find where the air lets go (stall)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from slipstream.aero.runner import AeroResult
from slipstream.shapes.scene import Setup
from slipstream.shapes.shape import Shape

Runner = Callable[[Shape, Setup], AeroResult]


@dataclass(frozen=True)
class SweepPoint:
    angle: float
    result: AeroResult


@dataclass(frozen=True)
class Stall:
    """What happened as the angle rose. ``kind`` is "sharp", "gentle" or "none"."""

    kind: str
    angle: float
    message: str


def angles(start: float = -5.0, stop: float = 20.0, step: float = 2.5) -> list[float]:
    """Evenly spaced angles, always including the last one."""
    if step <= 0 or stop < start:
        raise ValueError("the last angle must be above the first, with a positive step")
    count = int(np.floor((stop - start) / step + 1e-9)) + 1
    out = [round(start + k * step, 6) for k in range(count)]
    if out[-1] < stop - 1e-9:
        out.append(stop)
    return out


def sweep_setup(shape: Shape, base: Setup) -> Setup:
    """A slightly smaller, quicker grid for sweeps."""
    return replace(base, nx=300, ny=140)


def sweep(
    shape: Shape, setup: Setup, wanted: Sequence[float], runner: Runner,
    on_point: Callable[[SweepPoint], None] | None = None,
) -> list[SweepPoint]:  # fmt: skip
    """Run every angle in order, reporting each as it finishes."""
    out = []
    for angle in wanted:
        point = SweepPoint(angle, runner(shape, replace(setup, angle=angle)))
        out.append(point)
        if on_point:
            on_point(point)
    return out


def find_stall(points: Sequence[SweepPoint]) -> Stall:
    """Spot stall for a normal wing or an upside-down one.

    Sharp stall: the useful force drops while the angle still rises. Gentle stall:
    the force keeps creeping up but drag has more than doubled and the force-per-drag
    ratio is well past its best. Small, slow models usually stall gently.
    """
    pts = sorted(points, key=lambda p: p.angle)
    if len(pts) < 4:
        return Stall("none", 0.0, "Not enough angles yet to tell where it stalls.")
    a = np.array([p.angle for p in pts])
    lift = np.array([p.result.lift for p in pts])
    drag = np.array([p.result.drag for p in pts])
    top = float(np.ptp(lift)) or 1.0
    peak = int(np.argmax(lift))
    if 0 < peak < len(pts) - 1 and lift[peak] - lift[peak + 1 :].min() > 0.05 * top:
        return Stall(
            "sharp", float(a[peak]),
            f"Stall at about {a[peak]:g} degrees: past that the air rips off the top and "
            "lift drops.",
        )  # fmt: skip
    ratio = np.where(lift > 0, lift / np.maximum(drag, 1e-9), 0)
    best = int(np.argmax(ratio))
    doubled = np.flatnonzero((np.arange(len(pts)) > best) & (drag > 2 * drag.min()))
    late = [k for k in doubled if ratio[k] < 0.9 * ratio[best]]
    if late:
        k = late[0]
        return Stall(
            "gentle", float(a[k]),
            f"Gentle stall from about {a[k]:g} degrees: lift still creeps up, but drag has "
            f"doubled. Best bite for its drag is at {a[best]:g} degrees.",
        )  # fmt: skip
    return Stall("none", float(a[-1]), "No stall in this range: the air stays attached.")
