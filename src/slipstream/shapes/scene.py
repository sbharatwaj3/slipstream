"""Placing shapes in the tunnel: size, angle, ride height, floor and spinning wheels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes.geometry import contains, rotate
from slipstream.shapes.shape import Part, Shape
from slipstream.solver.tunnel import Body, Model, TunnelConfig, Wall

Array = NDArray[Any]
Ground = Literal["none", "fixed", "moving"]

# In a flat 2D world a wheel touching the road is a dam that seals off the floor.
# Real cars let air pass beside the wheels, so we float them this many cells up.
MIN_WHEEL_GAP = 5.0


@dataclass(frozen=True)
class Setup:
    """How a shape sits in the tunnel.

    ``angle`` tips the nose up (degrees). ``ride_height`` is the gap under the body
    as a fraction of its length, used only when there is a floor.
    """

    angle: float = 0.0
    ground: Ground = "none"
    ride_height: float = 0.05
    spin_wheels: bool = True
    reynolds: float = 5000.0
    model: Model = "mrt"
    nx: int = 400
    ny: int = 160
    size: float = 0.3
    nose: float = 0.25
    u0: float = 0.08

    @property
    def length(self) -> float:
        """Body length in grid cells."""
        return self.size * self.nx

    def tunnel_config(self) -> TunnelConfig:
        floor: Wall = {"none": "open", "fixed": "wall", "moving": "moving"}[self.ground]  # type: ignore[assignment]
        return TunnelConfig(
            nx=self.nx, ny=self.ny, u0=self.u0, reynolds=self.reynolds, length=self.length,
            model=self.model, floor=floor, kick=0.1 if self.ground == "none" else 0.0,
        )  # fmt: skip


def car_setup(**changes: Any) -> Setup:
    """The usual settings for a car: moving floor, spinning wheels, bigger in frame."""
    base: dict[str, Any] = {"ground": "moving", "size": 0.42, "nose": 0.18, "ride_height": 0.03}
    return Setup(**(base | changes))


def default_setup(shape: Shape) -> Setup:
    """Sensible tunnel settings for this kind of shape."""
    if shape.wheels:
        return car_setup()
    if shape.kind in ("floor", "car"):
        return Setup(ground="moving", ride_height=0.04, size=0.4, nose=0.2)
    x_y = shape.outline()
    height = float(np.ptp(x_y[:, 1])) if len(x_y) else 0.0
    return Setup(size=0.12 if height > 0.7 else 0.2 if height > 0.4 else 0.3)


def place(parts: Sequence[Part], setup: Setup) -> list[Part]:
    """Turn, scale and shift parts from shape units into grid cells."""
    if not parts:
        return []
    turned: list[tuple[Part, Array, Array | None]] = []
    for part in parts:
        # Nose up means the tail drops: clockwise for a nose on the left.
        outline = rotate(part.outline, -setup.angle, (0.25, 0.0))
        centre = None
        if part.spin:
            centre = rotate(np.array([part.spin[:2]]), -setup.angle, (0.25, 0.0))[0]
        turned.append((part, outline, centre))
    everything = np.concatenate([o for _, o, _ in turned])
    scale = setup.length
    x_shift = setup.nose * setup.nx - everything[:, 0].min() * scale
    if setup.ground == "none":
        middle = (everything[:, 1].min() + everything[:, 1].max()) / 2
        y_shift = (setup.ny - 1) / 2 - middle * scale
    else:
        gap = setup.ride_height * scale
        if any(part.spin for part in parts):
            gap = max(gap, MIN_WHEEL_GAP)
        y_shift = gap - 0.5 - everything[:, 1].min() * scale
    shift = np.array([x_shift, y_shift])
    out = []
    for part, outline, centre in turned:
        spin = None
        if centre is not None and part.spin:
            cx, cy = centre * scale + shift
            spin = (float(cx), float(cy), part.spin[2] * scale)
        out.append(Part(part.name, outline * scale + shift, spin))
    return out


def rasterise(parts: Sequence[Part], setup: Setup) -> Body:
    """Paint placed parts onto the grid. Later parts go on top of earlier ones."""
    ny, nx = setup.ny, setup.nx
    labels = np.zeros((ny, nx), dtype=np.int64)
    wall_u, wall_v = np.zeros((ny, nx)), np.zeros((ny, nx))
    spinning = setup.spin_wheels and setup.ground == "moving"
    for k, part in enumerate(place(parts, setup), 1):
        low = np.floor(part.outline.min(axis=0)).astype(int) - 1
        high = np.ceil(part.outline.max(axis=0)).astype(int) + 2
        x0, y0 = np.clip(low, 0, [nx, ny])
        x1, y1 = np.clip(high, 0, [nx, ny])
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        inside = contains(part.outline, xs.astype(float), ys.astype(float))
        labels[y0:y1, x0:x1][inside] = k
        wall_u[y0:y1, x0:x1][inside] = 0.0
        wall_v[y0:y1, x0:x1][inside] = 0.0
        if part.spin and spinning:
            cx, cy, radius = part.spin
            omega = setup.u0 / radius
            wall_u[y0:y1, x0:x1][inside] = -omega * (ys - cy)[inside]
            wall_v[y0:y1, x0:x1][inside] = omega * (xs - cx)[inside]
    # Keep the inlet and outlet clear so air can always get in and out.
    labels[:, :3] = 0
    labels[:, -3:] = 0
    return Body(labels, tuple(p.name for p in parts), wall_u, wall_v)
