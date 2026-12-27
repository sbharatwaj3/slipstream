"""The wind tunnel: sets up the grid, walls and bodies, runs steps, measures forces."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from slipstream.solver import kernels
from slipstream.solver.jit import KERNEL_LOCK
from slipstream.solver.kernels import EX, EY, MIRROR_Y, OPP, W

Array = NDArray[Any]
Wall = Literal["open", "slip", "wall", "moving", "periodic"]
Ends = Literal["flow", "periodic", "wall"]
Model = Literal["bgk", "mrt"]


class SolverDiverged(RuntimeError):
    """The numbers blew up: the flow was too fast or too sharp for the grid."""


@dataclass(frozen=True)
class TunnelConfig:
    """Everything that defines a tunnel run, apart from the body.

    Lengths are in grid cells, speeds in cells per step. ``u0`` should stay
    near 0.1 or lower: this method models slow (incompressible) air.

    Floor and ceiling types: ``open`` is still-pressure air blowing past (sound can
    escape), ``slip`` is a frictionless mirror, ``wall`` is a fixed surface,
    ``moving`` is a belt running at tunnel speed, ``periodic`` wraps around.
    """

    nx: int = 400
    ny: int = 160
    u0: float = 0.08
    reynolds: float = 5000.0
    length: float = 120.0
    model: Model = "mrt"
    smagorinsky: float = 0.17
    floor: Wall = "open"
    ceiling: Wall = "open"
    ends: Ends = "flow"
    lid_speed: float = 0.0
    floor_speed: float | None = None
    body_force: float = 0.0
    kick: float = 0.0
    sponge: float = 0.08
    ghost_floor: float = 0.5
    precision: Literal["f4", "f8"] = "f4"

    def __post_init__(self) -> None:
        if self.nx < 8 or self.ny < 4:
            raise ValueError("the tunnel needs at least 8 x 4 cells")
        if not 0 <= self.u0 <= 0.3:
            raise ValueError("u0 must be between 0 and 0.3 cells per step")
        if self.reynolds <= 0 or self.length <= 0:
            raise ValueError("Reynolds number and length must be positive")

    @property
    def speed_scale(self) -> float:
        return self.u0 or self.lid_speed or 0.1

    @property
    def viscosity(self) -> float:
        return self.speed_scale * self.length / self.reynolds

    @property
    def tau(self) -> float:
        return 3 * self.viscosity + 0.5


@dataclass
class Body:
    """A solid drawn on the grid.

    ``labels`` is 0 in open air and 1, 2, 3... inside each part, so forces can be
    reported part by part. ``wall_u``/``wall_v`` give the surface speed (wheels spin).
    """

    labels: NDArray[np.int64]
    names: tuple[str, ...] = ("body",)
    wall_u: Array | None = None
    wall_v: Array | None = None


@dataclass(frozen=True)
class Averages:
    """Time-averaged flow since the last ``reset_averages``."""

    steps: int
    rho: Array
    ux: Array
    uy: Array
    part_force: Array
    cell_force: Array


class Tunnel:
    """A running wind tunnel. Row 0 is the floor; column 0 is the inlet."""

    def __init__(self, config: TunnelConfig, body: Body | None = None) -> None:
        self.config = config
        self.dtype: Any = np.float32 if config.precision == "f4" else np.float64
        self.steps = 0
        shape = (config.ny, config.nx)
        self._f = np.zeros((9, *shape), dtype=self.dtype)
        self._g = np.zeros_like(self._f)
        self.drag_history: list[float] = []
        self.lift_history: list[float] = []
        self.set_body(body or Body(np.zeros(shape, dtype=np.int64), ()))
        self.reset()

    # ---- set-up -------------------------------------------------------------

    def reset(self) -> None:
        """Start again with smooth, uniform air."""
        cfg = self.config
        shape = (cfg.ny, cfg.nx)
        ux = np.full(shape, cfg.u0 if cfg.ends == "flow" else 0.0)
        uy = np.zeros(shape)
        if cfg.kick:
            # A tiny deterministic nudge so symmetric wakes start to swing.
            ys, xs = np.mgrid[0 : cfg.ny, 0 : cfg.nx]
            r2 = (xs - cfg.nx * 0.4) ** 2 + (ys - cfg.ny / 2) ** 2
            uy = cfg.kick * cfg.u0 * np.exp(-r2 / (2 * (cfg.ny / 20) ** 2))
        self._f[:] = kernels.equilibrium(np.zeros(shape), ux, uy)
        self._f[:, self.solid] = 0
        self.steps = 0
        self.drag_history.clear()
        self.lift_history.clear()
        self.reset_averages()

    def set_body(self, body: Body) -> None:
        """Swap the body while the air keeps flowing."""
        cfg = self.config
        if body.labels.shape != (cfg.ny, cfg.nx):
            raise ValueError(f"body is {body.labels.shape}, tunnel is {(cfg.ny, cfg.nx)}")
        self.body = body
        self.solid: NDArray[np.bool_] = body.labels > 0
        self._f[:, self.solid] = 0
        self._build_tables()
        self.reset_averages()

    def set_config(self, **changes: Any) -> None:
        """Change speed, viscosity or floor type without stopping the air."""
        new = replace(self.config, **changes)
        if (new.nx, new.ny, new.precision) != (
            self.config.nx,
            self.config.ny,
            self.config.precision,
        ):
            raise ValueError("grid size and precision are fixed; make a new tunnel instead")
        self.config = new
        self._build_tables()
        self.reset_averages()

    def _build_tables(self) -> None:
        """Work out, for each cell touching something, where its incoming air comes from."""
        cfg = self.config
        ny, nx = cfg.ny, cfg.nx
        solid = self.solid
        near = solid.copy()
        for i in range(1, 9):
            near |= np.roll(solid, (int(EY[i]), int(EX[i])), axis=(0, 1))
        near[0] = near[-1] = True
        near[:, 0] = near[:, -1] = True
        sy, sx = np.nonzero(near)
        count = len(sy)
        src = np.zeros((count, 9), dtype=np.int64)
        add = np.zeros((count, 9), dtype=np.float64)
        gain = np.ones((count, 9), dtype=np.float64)
        part = np.zeros((count, 9), dtype=np.int64)
        layer = ny * nx
        floor_u = 0.0
        if cfg.floor == "moving":
            floor_u = cfg.u0 if cfg.floor_speed is None else cfg.floor_speed
        ceiling_u = cfg.lid_speed or (cfg.u0 if cfg.ceiling == "moving" else 0.0)
        wall_u = self.body.wall_u if self.body.wall_u is not None else np.zeros((ny, nx))
        wall_v = self.body.wall_v if self.body.wall_v is not None else np.zeros((ny, nx))
        wraps_y = cfg.floor == "periodic" or cfg.ceiling == "periodic"
        wraps_x = cfg.ends == "periodic"
        for i in range(9):
            ex, ey, back = int(EX[i]), int(EY[i]), int(OPP[i])
            fx, fy = sx - ex, sy - ey
            below, above = fy < 0, fy >= ny
            out_x = (fx < 0) | (fx >= nx)
            if wraps_x:
                fx, out_x = fx % nx, np.zeros(count, dtype=bool)
            if wraps_y:
                fy = fy % ny
                below = above = np.zeros(count, dtype=bool)
            cx, cy = np.clip(fx, 0, nx - 1), np.clip(fy, 0, ny - 1)
            inside = ~(below | above | out_x)
            origin = i * layer + cy * nx + cx
            bounce = back * layer + sy * nx + sx
            hit = inside & solid[cy, cx]
            origin = np.where(hit | out_x, bounce, origin)
            # Wall velocity is sampled halfway along the link, on the surface itself.
            push = 6 * W[i] * (ex * wall_u[cy, cx] + ey * wall_v[cy, cx])
            add[:, i] = np.where(hit, push, 0.0)
            part[:, i] = np.where(hit, self.body.labels[cy, cx], 0)
            for edge, kind, speed in (
                (below, cfg.floor, floor_u),
                (above, cfg.ceiling, ceiling_u),
            ):
                slips = edge & ~out_x & (kind == "slip")
                slips &= ~solid[sy, cx]
                mirror = int(MIRROR_Y[i]) * layer + sy * nx + cx
                origin = np.where(edge, np.where(slips, mirror, bounce), origin)
                if kind == "open":
                    fresh = W[i] * (3 * ex * cfg.u0 + 4.5 * (ex * cfg.u0) ** 2 - 1.5 * cfg.u0**2)
                    add[:, i] = np.where(edge, fresh, add[:, i])
                    gain[edge, i] = 0.0
                elif kind != "slip":
                    add[:, i] = np.where(edge, 6 * W[i] * ex * speed, add[:, i])
            src[:, i] = origin
        part[solid[sy, sx]] = 0  # solid cells feel nothing; only the air beside them pushes
        order = np.searchsorted(sy, np.arange(ny + 1))
        tau = np.full(nx, cfg.tau)
        if cfg.ends == "flow" and cfg.sponge > 0:
            # Thicken the air near the exit so swirls leave quietly.
            width = max(2, int(nx * cfg.sponge))
            ramp = np.linspace(0, 1, width) ** 2
            tau[-width:] += ramp * 0.15
        self._sy, self._sx, self._rows = sy, sx, order.astype(np.int64)
        self._special_solid = solid[sy, sx]
        self._src, self._part = src, part
        self._add = add.astype(self.dtype)
        self._gain = gain.astype(self.dtype)
        self._tau = tau.astype(self.dtype)
        self._smag = self.dtype(18 * np.sqrt(2) * cfg.smagorinsky**2)
        self._s_q = self.dtype(kernels.heat_flux_rate(cfg.tau, cfg.ghost_floor))
        self._u_in = np.full(ny, cfg.u0, dtype=self.dtype)
        self._link_acc = np.zeros((count, 2))
        self._row_force = np.zeros(
            (ny, max(len(self.body.names), int(self.body.labels.max())) + 1, 2)
        )

    # ---- running ------------------------------------------------------------

    def step(self, count: int = 1) -> None:
        """Move time forward."""
        cfg = self.config
        scale = 1.0 / (0.5 * cfg.speed_scale**2 * cfg.length)
        force = np.zeros(2)
        with KERNEL_LOCK:
            for _ in range(count):
                kernels.step(
                    self._f, self._g, self._tau, self._smag, cfg.model == "mrt", self.dtype(1),
                    self._s_q, self._rows, self._sy, self._sx, self._special_solid, self._src,
                    self._gain, self._add, self._part, self._row_force, self._link_acc,
                    cfg.ends == "flow", self._u_in,
                )  # fmt: skip
                self._f, self._g = self._g, self._f
                if cfg.body_force:
                    self._push_air(cfg.body_force)
                self.steps += 1
                self._avg_steps += 1
                force = self._row_force.sum(axis=0)
                self._avg_force += force
                self.drag_history.append(float(force[:, 0].sum()) * scale)
                self.lift_history.append(float(force[:, 1].sum()) * scale)
                if not np.isfinite(self.drag_history[-1]):
                    break
        if count and not np.isfinite(self._f[0, :, -2].sum() + force.sum()):
            raise SolverDiverged(
                "The air went unstable. Try a lower Reynolds number, a smoother shape, "
                "or the MRT model."
            )

    def _push_air(self, force: float) -> None:
        """Push all the air sideways a little (exact-difference forcing), for channel flow."""
        rho, ux, uy = kernels.macros(self._f)
        kick = kernels.equilibrium(rho - 1, ux + force / rho, uy) - kernels.equilibrium(
            rho - 1, ux, uy
        )
        kick[:, self.solid] = 0
        self._f += kick.astype(self.dtype)

    # ---- measuring ----------------------------------------------------------

    def fields(self) -> tuple[Array, Array, Array]:
        """Density, x velocity and y velocity right now."""
        with KERNEL_LOCK:
            rho, ux, uy = kernels.fields(self._f)
        if self.config.body_force:
            ux = ux + self.config.body_force / (2 * rho)
        return rho, ux, uy

    @property
    def mass(self) -> float:
        """Total mass of air in the open cells."""
        return float((~self.solid).sum() + self._f.astype(np.float64).sum())

    @property
    def drag(self) -> float:
        """Latest drag coefficient, averaged over two steps (the method ticks odd-even)."""
        return sum(self.drag_history[-2:]) / 2

    @property
    def lift(self) -> float:
        return sum(self.lift_history[-2:]) / 2

    def reset_averages(self) -> None:
        self._avg_steps = 0
        self._avg_samples = 0
        self._avg_fields = np.zeros((3, self.config.ny, self.config.nx))
        self._avg_force = np.zeros(self._row_force.shape[1:])
        self._link_acc[:] = 0

    def sample(self) -> None:
        """Add the current flow picture to the running average."""
        self._avg_fields += np.stack(self.fields())
        self._avg_samples += 1

    def averages(self) -> Averages:
        """Mean flow and mean force (as coefficients) since the last reset."""
        if self._avg_samples == 0:
            self.sample()
        cfg = self.config
        steps = max(1, self._avg_steps)
        scale = 1.0 / (0.5 * cfg.speed_scale**2 * cfg.length * steps)
        cell_force = np.zeros((cfg.ny, cfg.nx, 2))
        cell_force[self._sy, self._sx] = self._link_acc * scale
        rho, ux, uy = self._avg_fields / self._avg_samples
        return Averages(steps, rho, ux, uy, self._avg_force * scale, cell_force)

    def state(self) -> Array:
        """A copy of the raw populations, for exact comparisons."""
        return self._f.copy()
