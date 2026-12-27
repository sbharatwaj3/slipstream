"""Run a shape in the tunnel until the air settles, then average the forces."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes.scene import Setup, place, rasterise
from slipstream.shapes.shape import Part, Shape
from slipstream.solver import Tunnel, analysis

Array = NDArray[Any]
Progress = Callable[[float], None]

# Bump when the solver or the averaging changes, so old cached runs are not reused.
SOLVER_VERSION = 1


class RunCancelled(Exception):
    """The player stopped the run."""


@dataclass(frozen=True)
class AeroResult:
    """Averaged result of one tunnel run. All forces are coefficients based on length."""

    drag: float
    lift: float
    pressure_drag: float
    friction_drag: float
    lift_wobble: float
    strouhal: float
    balance: float
    wake_height: float
    recirculation: float
    steps: int
    parts: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def downforce(self) -> float:
        return -self.lift

    @property
    def efficiency(self) -> float:
        """Lift (or downforce) you get for each unit of drag."""
        return abs(self.lift) / self.drag if self.drag > 1e-9 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"parts": {k: list(v) for k, v in self.parts.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AeroResult:
        parts: Any = {str(k): (float(v[0]), float(v[1])) for k, v in data["parts"].items()}
        return cls(**(data | {"parts": parts}))


@dataclass(frozen=True)
class FlowPicture:
    """The time-averaged flow around the body, for pictures and reports."""

    rho: Array
    ux: Array
    uy: Array
    labels: Array
    cell_force: Array
    names: tuple[str, ...]
    setup: Setup
    drag_history: Array
    lift_history: Array


def run_key(parts: Sequence[Part], setup: Setup, settle: int, steps: int) -> str:
    """A fingerprint of everything that affects the answer."""
    digest = hashlib.sha256()
    digest.update(json.dumps([SOLVER_VERSION, asdict(setup), settle, steps]).encode())
    for part in parts:
        digest.update(part.name.encode())
        digest.update(np.round(part.outline, 6).tobytes())
        digest.update(json.dumps(part.spin).encode())
    return digest.hexdigest()[:32]


def default_steps(setup: Setup) -> tuple[int, int]:
    """Settling and measuring times: about 3 then 4 body lengths of tunnel air."""
    crossing = setup.nx / setup.u0
    return int(crossing * 0.8), int(crossing * 1.0)


def run(
    parts: Sequence[Part], setup: Setup, *, settle: int | None = None, steps: int | None = None,
    progress: Progress | None = None,
) -> tuple[AeroResult, FlowPicture]:  # fmt: skip
    """Blow air over the parts and measure. Same inputs always give the same answer."""
    auto_settle, auto_steps = default_steps(setup)
    settle = auto_settle if settle is None else settle
    steps = max(50, auto_steps if steps is None else steps)
    tunnel = Tunnel(setup.tunnel_config(), rasterise(parts, setup))
    chunk, done, total = 50, 0, settle + steps
    while done < settle:
        n = min(chunk, settle - done)
        tunnel.step(n)
        done += n
        if progress:
            progress(done / total)
    tunnel.reset_averages()
    start = len(tunnel.drag_history)
    while done < total:
        n = min(chunk, total - done)
        tunnel.step(n)
        tunnel.sample()
        done += n
        if progress:
            progress(done / total)
    return _measure(tunnel, parts, setup, start, steps)


def _measure(
    tunnel: Tunnel, parts: Sequence[Part], setup: Setup, start: int, steps: int
) -> tuple[AeroResult, FlowPicture]:
    avg = tunnel.averages()
    labels = tunnel.body.labels
    drag, lift = (float(v) for v in avg.part_force.sum(axis=0))
    p_drag, _ = analysis.pressure_force(avg.rho, labels, setup.u0, setup.length)
    lift_series = np.array(tunnel.lift_history[start:])
    by_part = {
        name: (float(avg.part_force[k, 0]), float(avg.part_force[k, 1]))
        for k, name in enumerate(tunnel.body.names, 1)
    }
    solid = tunnel.solid
    columns = np.flatnonzero(solid.any(axis=0))
    tail = int(columns[-1]) if len(columns) else setup.nx // 2
    nose = int(columns[0]) if len(columns) else 0
    span = max(1, tail - nose)
    # Balance: where along the body the vertical force acts (0 = nose, 1 = tail).
    fy = avg.cell_force[..., 1]
    where = (np.arange(setup.nx) - nose) / span
    balance = float((fy * where).sum() / lift) if abs(lift) > 0.02 else 0.5
    result = AeroResult(
        drag=drag,
        lift=lift,
        pressure_drag=p_drag,
        friction_drag=drag - p_drag,
        lift_wobble=float(lift_series.std()),
        strouhal=analysis.strouhal(lift_series, setup.u0, setup.length),
        balance=float(np.clip(balance, -1.0, 2.0)),
        wake_height=analysis.wake_height(avg.ux, solid, setup.u0, tail + int(0.3 * setup.length))
        / setup.length,
        recirculation=analysis.recirculation_area(avg.ux, solid) / setup.length**2,
        steps=steps,
        parts=by_part,
    )
    picture = FlowPicture(
        avg.rho, avg.ux, avg.uy, labels, avg.cell_force, tunnel.body.names, setup,
        np.array(tunnel.drag_history), np.array(tunnel.lift_history),
    )  # fmt: skip
    return result, picture


def run_shape(shape: Shape, setup: Setup, **kwargs: Any) -> tuple[AeroResult, FlowPicture]:
    """Convenience wrapper for a single designed shape."""
    problems = shape.problems()
    if problems:
        raise ValueError(" ".join(problems))
    return run(shape.parts(), setup, **kwargs)


def placed_height(parts: Sequence[Part], setup: Setup) -> float:
    """Front height of the placed parts, in grid cells."""
    outlines = [p.outline for p in place(parts, setup)]
    if not outlines:
        return 0.0
    every = np.concatenate(outlines)
    return float(np.ptp(every[:, 1]))
