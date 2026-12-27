"""Textbook flows with known answers, used to prove the solver is honest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.solver.analysis import strouhal
from slipstream.solver.tunnel import Body, Model, Tunnel, TunnelConfig

Array = NDArray[Any]

# Ghia, Ghia & Shin (1982), lid-driven cavity, Re = 100, u on the vertical centreline.
GHIA_Y = np.array([0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172,
                   0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766])  # fmt: skip
GHIA_U = np.array([-0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090,
                   -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871,
                   0.84123])  # fmt: skip


def cylinder_body(nx: int, ny: int, cx: float, cy: float, diameter: float) -> Body:
    ys, xs = np.mgrid[0:ny, 0:nx]
    labels = ((xs - cx) ** 2 + (ys - cy) ** 2 <= (diameter / 2) ** 2).astype(np.int64)
    return Body(labels, ("cylinder",))


@dataclass(frozen=True)
class CylinderResult:
    drag: float
    lift_amplitude: float
    strouhal: float
    tunnel: Tunnel


def cylinder(
    diameter: int = 16, reynolds: float = 100.0, model: Model = "mrt", spans: float = 90.0
) -> CylinderResult:
    """Flow past a round pole. Textbook at Re 100: Cd about 1.33-1.4, Strouhal about 0.165.

    ``spans`` is how long to run, counted in pole diameters of passing air.
    """
    nx, ny = 32 * diameter, 30 * diameter
    cfg = TunnelConfig(
        nx=nx, ny=ny, u0=0.1, reynolds=reynolds, length=diameter, model=model, smagorinsky=0.0,
        floor="open", ceiling="open", kick=0.5,
    )  # fmt: skip
    tunnel = Tunnel(cfg, cylinder_body(nx, ny, 12 * diameter, (ny - 1) / 2, diameter))
    total = int(spans * diameter / cfg.u0)
    tunnel.step(total)
    tail = total * 2 // 5
    drag = np.array(tunnel.drag_history[-tail:])
    lift = np.array(tunnel.lift_history[-tail:])
    return CylinderResult(
        float(drag.mean()),
        float((lift.max() - lift.min()) / 2),
        strouhal(lift, cfg.u0, diameter),
        tunnel,
    )


def cavity(size: int = 96, reynolds: float = 100.0, model: Model = "mrt") -> tuple[Array, Array]:
    """A box of air stirred by a sliding lid. Returns height and u/lid on the centreline."""
    cfg = TunnelConfig(
        nx=size, ny=size, u0=0.0, lid_speed=0.1, reynolds=reynolds, length=size, model=model,
        smagorinsky=0.0, floor="wall", ceiling="wall", ends="wall", precision="f8",
    )  # fmt: skip
    tunnel = Tunnel(cfg)
    tunnel.step(int(30 * size / cfg.lid_speed))
    _, ux, _ = tunnel.fields()
    middle = ux[:, size // 2 - 1 : size // 2 + 1].mean(axis=1)
    return (np.arange(size) + 0.5) / size, middle / cfg.lid_speed


def channel(height: int = 32, model: Model = "mrt") -> tuple[Array, Array, Array]:
    """Air pushed between two plates. Returns height, computed speed, exact parabola."""
    u_max, viscosity = 0.05, 0.1
    force = 8 * viscosity * u_max / height**2
    cfg = TunnelConfig(
        nx=8, ny=height, u0=0.0, lid_speed=0.0, reynolds=0.1 * height / viscosity, length=height,
        model=model, smagorinsky=0.0, floor="wall", ceiling="wall", ends="periodic",
        body_force=force, precision="f8",
    )  # fmt: skip
    tunnel = Tunnel(cfg)
    tunnel.step(int(1.5 * height**2 / viscosity))
    _, ux, _ = tunnel.fields()
    y = np.arange(height) + 0.5
    exact = force / (2 * viscosity) * y * (height - y)
    return y / height, ux[:, 4], exact
