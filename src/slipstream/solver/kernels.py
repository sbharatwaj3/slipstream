"""The number-crunching heart: one lattice Boltzmann step.

Air is modelled as crowds of imaginary particles on a grid. In each cell the
crowd is split into nine groups: one resting, eight heading to a neighbour.
Every step does two things:

* stream: each group hops to the neighbour it was heading for;
* collide: groups in a cell bump into each other and drift toward balance.

Numbers are stored as *deviations* from still air (``f - w``), which keeps
32-bit floats accurate because the values that matter are tiny.

Every wall, floor and body is described by a lookup table built once in
``tunnel.py``: for each special cell and direction, where the incoming group
comes from (``src``), how much of it survives (``gain``: 1, or 0 where it leaves
through an open edge), what a moving wall adds to it (``add``), and which body
part it bounced off (``part``). That keeps the loops below short, and lets the
Numba and NumPy versions share the same boundary logic.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.solver.jit import HAVE_NUMBA, njit, prange

Array = NDArray[Any]

#          rest  E  N  W  S  NE  NW  SW  SE
EX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
EY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
MIRROR_Y = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5], dtype=np.int64)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=np.float64)

# MRT relaxation rates for the energy moments. The heat-flux rate is chosen per run.
S_E, S_EPS = 1.4, 1.4
SPEED_GUARD = 1.5 * 0.25**2


def heat_flux_rate(tau: float) -> float:
    """Pick the relaxation rate for the heat-flux moments from the air's thickness.

    Thick air (tau above 0.54) gets the "magic" rate, which puts bounce-back walls
    exactly halfway between cells. In thin air that rate lets a checkerboard ripple
    grow, so we slide over to 1.6, which stays quiet up to Reynolds 100,000.
    """
    magic = 1.0 / (0.5 + 3.0 / 16.0 / (tau - 0.5))
    thick = min(1.0, max(0.0, (tau - 0.515) / 0.025))
    return magic * thick + 1.6 * (1 - thick)


@njit(inline=True)
def _collide(
    f0: Any,
    f1: Any,
    f2: Any,
    f3: Any,
    f4: Any,
    f5: Any,
    f6: Any,
    f7: Any,
    f8: Any,
    tau: Any,
    smag: Any,
    mrt: Any,
    one: Any,
    s_q: Any,
) -> tuple[Any, ...]:
    """Relax nine groups toward balance. Works on scalars and on whole arrays."""
    w0 = one * 4 / 9
    w1 = one / 9
    w2 = one / 36
    three = one * 3
    h45 = one * 4.5
    h15 = one * 1.5
    drho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
    rho = one + drho
    inv = one / rho
    ux = (f1 - f3 + f5 - f6 - f7 + f8) * inv
    uy = (f2 - f4 + f5 + f6 - f7 - f8) * inv
    usq = h15 * (ux * ux + uy * uy)
    a = ux + uy
    b = uy - ux
    # n = distance from balance ("non-equilibrium")
    n0 = f0 - w0 * (drho - rho * usq)
    n1 = f1 - w1 * (drho + rho * (three * ux + h45 * ux * ux - usq))
    n3 = f3 - w1 * (drho + rho * (-three * ux + h45 * ux * ux - usq))
    n2 = f2 - w1 * (drho + rho * (three * uy + h45 * uy * uy - usq))
    n4 = f4 - w1 * (drho + rho * (-three * uy + h45 * uy * uy - usq))
    n5 = f5 - w2 * (drho + rho * (three * a + h45 * a * a - usq))
    n7 = f7 - w2 * (drho + rho * (-three * a + h45 * a * a - usq))
    n6 = f6 - w2 * (drho + rho * (three * b + h45 * b * b - usq))
    n8 = f8 - w2 * (drho + rho * (-three * b + h45 * b * b - usq))
    # Smagorinsky: where the air is sheared hard, add eddy viscosity.
    diag = n5 + n6 + n7 + n8
    pxx = n1 + n3 + diag
    pyy = n2 + n4 + diag
    pxy = n5 - n6 + n7 - n8
    stress = np.sqrt(pxx * pxx + pyy * pyy + (one + one) * pxy * pxy)
    tau_eff = (tau + np.sqrt(tau * tau + smag * stress * inv)) * (one / 2)
    # Safety cushion: past a quarter of a cell per step (three times tunnel speed) the
    # method nears its speed limit, so thicken the air there before it can blow up.
    tau_eff = tau_eff + one * 6 * np.maximum(usq - one * SPEED_GUARD, one * 0)
    om = one / tau_eff
    if not mrt:
        return (
            f0 - om * n0,
            f1 - om * n1,
            f2 - om * n2,
            f3 - om * n3,
            f4 - om * n4,
            f5 - om * n5,
            f6 - om * n6,
            f7 - om * n7,
            f8 - om * n8,
        )
    axis = n1 + n2 + n3 + n4
    four = one * 4
    two = one * 2
    e = (-four * n0 - axis + two * diag) * (one * S_E / 36)
    eps = (four * n0 - two * axis + diag) * (one * S_EPS / 36)
    qx = (-two * n1 + two * n3 + n5 - n6 - n7 + n8) * (s_q / 12)
    qy = (-two * n2 + two * n4 + n5 + n6 - n7 - n8) * (s_q / 12)
    pd = (n1 - n2 + n3 - n4) * om * (one / 4)
    ps = pxy * om * (one / 4)
    ax = -e - two * eps
    dg = two * e + eps
    return (
        f0 - (four * eps - four * e),
        f1 - (ax - two * qx + pd),
        f2 - (ax - two * qy - pd),
        f3 - (ax + two * qx + pd),
        f4 - (ax + two * qy - pd),
        f5 - (dg + qx + qy + ps),
        f6 - (dg - qx + qy - ps),
        f7 - (dg - qx - qy + ps),
        f8 - (dg + qx - qy - ps),
    )


@njit(parallel=True)
def _step_numba(
    f: Any,
    g: Any,
    tau: Any,
    smag: Any,
    mrt: Any,
    one: Any,
    s_q: Any,
    rows: Any,
    sy: Any,
    sx: Any,
    solid: Any,
    src: Any,
    gain: Any,
    add: Any,
    part: Any,
    row_force: Any,
    link_acc: Any,
    flow: Any,
    u_in: Any,
) -> None:
    ny, nx = f.shape[1], f.shape[2]
    flat = f.ravel()
    for y in prange(ny):
        # Fast lane: treat every inner cell as open air, no questions asked.
        if 0 < y < ny - 1:
            f0, f1, f2, f3, f4 = f[0, y], f[1, y], f[2, y - 1], f[3, y], f[4, y + 1]
            f5, f6, f7, f8 = f[5, y - 1], f[6, y - 1], f[7, y + 1], f[8, y + 1]
            g0, g1, g2, g3, g4 = g[0, y], g[1, y], g[2, y], g[3, y], g[4, y]
            g5, g6, g7, g8 = g[5, y], g[6, y], g[7, y], g[8, y]
            if mrt:
                for x in range(1, nx - 1):
                    r = _collide(
                        f0[x], f1[x - 1], f2[x], f3[x + 1], f4[x],
                        f5[x - 1], f6[x + 1], f7[x + 1], f8[x - 1],
                        tau[x], smag, True, one, s_q,
                    )  # fmt: skip
                    g0[x], g1[x], g2[x], g3[x], g4[x], g5[x], g6[x], g7[x], g8[x] = r
            else:
                for x in range(1, nx - 1):
                    r = _collide(
                        f0[x], f1[x - 1], f2[x], f3[x + 1], f4[x],
                        f5[x - 1], f6[x + 1], f7[x + 1], f8[x - 1],
                        tau[x], smag, False, one, s_q,
                    )  # fmt: skip
                    g0[x], g1[x], g2[x], g3[x], g4[x], g5[x], g6[x], g7[x], g8[x] = r
        # Slow lane: redo cells that touch a wall, a body or the edge.
        for k in range(row_force.shape[1]):
            row_force[y, k, 0] = 0.0
            row_force[y, k, 1] = 0.0
        for n in range(rows[y], rows[y + 1]):
            x = sx[n]
            if solid[n]:
                for i in range(9):
                    g[i, y, x] = 0
                continue
            p0 = flat[src[n, 0]]
            p1 = flat[src[n, 1]] * gain[n, 1] + add[n, 1]
            p2 = flat[src[n, 2]] * gain[n, 2] + add[n, 2]
            p3 = flat[src[n, 3]] * gain[n, 3] + add[n, 3]
            p4 = flat[src[n, 4]] * gain[n, 4] + add[n, 4]
            p5 = flat[src[n, 5]] * gain[n, 5] + add[n, 5]
            p6 = flat[src[n, 6]] * gain[n, 6] + add[n, 6]
            p7 = flat[src[n, 7]] * gain[n, 7] + add[n, 7]
            p8 = flat[src[n, 8]] * gain[n, 8] + add[n, 8]
            for i in range(1, 9):
                k = part[n, i]
                if k > 0:
                    push = 2.0 * float(flat[src[n, i]]) + float(add[n, i])
                    row_force[y, k, 0] -= EX[i] * push
                    row_force[y, k, 1] -= EY[i] * push
                    link_acc[n, 0] -= EX[i] * push
                    link_acc[n, 1] -= EY[i] * push
            r = _collide(p0, p1, p2, p3, p4, p5, p6, p7, p8, tau[x], smag, mrt, one, s_q)
            g[0, y, x], g[1, y, x], g[2, y, x] = r[0], r[1], r[2]
            g[3, y, x], g[4, y, x], g[5, y, x] = r[3], r[4], r[5]
            g[6, y, x], g[7, y, x], g[8, y, x] = r[6], r[7], r[8]
        if flow:
            _open_ends(g, y, nx, u_in[y], one)


@njit(inline=True)
def _open_ends(g: Any, y: Any, nx: Any, u_in: Any, one: Any) -> None:
    """Fresh air in on the left at a set speed; air leaves on the right at rest pressure."""
    for side in range(2):
        here = 0 if side == 0 else nx - 1
        there = 1 if side == 0 else nx - 2
        drho = one * 0
        jx = one * 0
        jy = one * 0
        for i in range(9):
            v = g[i, y, there]
            drho += v
            jx += v * EX[i]
            jy += v * EY[i]
        rho = one + drho
        ux = jx / rho
        uy = jy / rho
        if side == 0:
            dr2, vx, vy = drho, u_in, one * 0
        else:
            dr2, vx, vy = one * 0, max(ux, one * 0), uy
        rho2 = one + dr2
        for i in range(9):
            cu = 3 * (EX[i] * ux + EY[i] * uy)
            cv = 3 * (EX[i] * vx + EY[i] * vy)
            eq1 = W[i] * (drho + rho * (cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy)))
            eq2 = W[i] * (dr2 + rho2 * (cv + 0.5 * cv * cv - 1.5 * (vx * vx + vy * vy)))
            g[i, y, here] = eq2 + (g[i, y, there] - eq1)


def _step_numpy(
    f: Array, g: Array, tau: Array, smag: Any, mrt: bool, one: Any, s_q: Any, rows: Array,
    sy: Array, sx: Array, solid: Array, src: Array, gain: Array, add: Array, part: Array,
    row_force: Array, link_acc: Array, flow: bool, u_in: Array,
) -> None:  # fmt: skip
    """The same step written with whole-array NumPy operations."""
    pulled = np.empty_like(f)
    for i in range(9):
        pulled[i] = np.roll(f[i], (int(EY[i]), int(EX[i])), axis=(0, 1))
    raw = f.ravel()[src]
    pulled[:, sy, sx] = (raw * gain + add).T
    row_force[:] = 0.0
    push = (2.0 * raw.astype(np.float64) + add) * (part > 0)
    link_acc[:, 0] -= push @ EX
    link_acc[:, 1] -= push @ EY
    for i in range(1, 9):
        hit = np.nonzero(part[:, i] > 0)[0]
        np.subtract.at(row_force[:, :, 0], (sy[hit], part[hit, i]), EX[i] * push[hit, i])
        np.subtract.at(row_force[:, :, 1], (sy[hit], part[hit, i]), EY[i] * push[hit, i])
    collide: Any = _collide
    out = collide(*pulled, tau[None, :], smag, mrt, one, s_q)
    for i in range(9):
        g[i] = out[i]
    g[:, sy[solid], sx[solid]] = 0
    if flow:
        ex = EX.astype(f.dtype)[:, None]
        ey = EY.astype(f.dtype)[:, None]
        w = W.astype(f.dtype)[:, None]
        for here, there in ((0, 1), (-1, -2)):
            near = g[:, :, there]
            drho = near.sum(axis=0)
            rho = one + drho
            ux = (near * ex).sum(axis=0) / rho
            uy = (near * ey).sum(axis=0) / rho
            if here == 0:
                dr2, vx, vy = drho, u_in, np.zeros_like(uy)
            else:
                dr2, vx, vy = np.zeros_like(drho), np.maximum(ux, 0), uy
            g[:, :, here] = (
                near + _equilibrium(dr2, vx, vy, ex, ey, w) - _equilibrium(drho, ux, uy, ex, ey, w)
            )


def _equilibrium(drho: Array, ux: Array, uy: Array, ex: Array, ey: Array, w: Array) -> Array:
    cu = 3 * (ex * ux + ey * uy)
    out: Array = w * (drho + (1 + drho) * (cu + cu * cu / 2 - 1.5 * (ux * ux + uy * uy)))
    return out


def equilibrium(drho: Array, ux: Array, uy: Array) -> Array:
    """Balanced populations (as deviations from still air) for whole fields."""
    shape = (9,) + (1,) * ux.ndim
    return _equilibrium(drho, ux, uy, EX.reshape(shape), EY.reshape(shape), W.reshape(shape))


step = _step_numba if HAVE_NUMBA else _step_numpy


def macros(f: Array) -> tuple[Array, Array, Array]:
    """Density and velocity in every cell."""
    rho = 1 + f.sum(axis=0)
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
    uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
    return rho, ux, uy


@njit(parallel=True)
def _macros_numba(f: Any, rho: Any, ux: Any, uy: Any) -> None:
    ny, nx = f.shape[1], f.shape[2]
    for y in prange(ny):
        for x in range(nx):
            f1, f2, f3, f4 = f[1, y, x], f[2, y, x], f[3, y, x], f[4, y, x]
            f5, f6, f7, f8 = f[5, y, x], f[6, y, x], f[7, y, x], f[8, y, x]
            r = 1 + (f[0, y, x] + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8)
            rho[y, x] = r
            ux[y, x] = (f1 - f3 + f5 - f6 - f7 + f8) / r
            uy[y, x] = (f2 - f4 + f5 + f6 - f7 - f8) / r


def fields(f: Array) -> tuple[Array, Array, Array]:
    """Density and velocity, using the fastest version available."""
    if not HAVE_NUMBA:
        return macros(f)
    rho, ux, uy = np.empty_like(f[0]), np.empty_like(f[0]), np.empty_like(f[0])
    _macros_numba(f, rho, ux, uy)
    return rho, ux, uy


@njit()
def advect(
    px: Any, py: Any, age: Any, ux: Any, uy: Any, solid: Any, dt: Any, substeps: Any
) -> None:
    """Carry smoke particles along with the air (midpoint rule). Dead ones get age -1."""
    ny, nx = ux.shape
    for n in range(px.shape[0]):
        if age[n] < 0:
            continue
        x, y = px[n], py[n]
        h = dt / substeps
        for _ in range(substeps):
            u, v = _bilinear(ux, uy, x, y, nx, ny)
            u, v = _bilinear(ux, uy, x + 0.5 * h * u, y + 0.5 * h * v, nx, ny)
            x += h * u
            y += h * v
        age[n] += 1
        ix, iy = int(x + 0.5), int(y + 0.5)
        if ix < 0 or iy < 0 or ix >= nx or iy >= ny or solid[iy, ix]:
            age[n] = -1
        px[n], py[n] = x, y


@njit(inline=True)
def _bilinear(ux: Any, uy: Any, x: Any, y: Any, nx: Any, ny: Any) -> tuple[Any, Any]:
    x = min(max(x, 0.0), nx - 1.001)
    y = min(max(y, 0.0), ny - 1.001)
    i, j = int(x), int(y)
    a, b = x - i, y - j
    w00, w10, w01, w11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
    u = w00 * ux[j, i] + w10 * ux[j, i + 1] + w01 * ux[j + 1, i] + w11 * ux[j + 1, i + 1]
    v = w00 * uy[j, i] + w10 * uy[j, i + 1] + w01 * uy[j + 1, i] + w11 * uy[j + 1, i + 1]
    return u, v


@njit()
def trace_lines(
    seed_x: Any, seed_y: Any, ux: Any, uy: Any, solid: Any, out: Any, steps: Any, h: Any
) -> None:
    """Follow the arrows from each seed point. ``out[k, s] = (x, y)``; NaN after it ends."""
    ny, nx = ux.shape
    for k in range(seed_x.shape[0]):
        x, y = seed_x[k], seed_y[k]
        alive = True
        for s in range(steps):
            if not alive:
                out[k, s, 0] = np.nan
                out[k, s, 1] = np.nan
                continue
            out[k, s, 0] = x
            out[k, s, 1] = y
            u, v = _bilinear(ux, uy, x, y, nx, ny)
            speed = np.sqrt(u * u + v * v)
            if speed < 1e-6:
                alive = False
                continue
            u, v = _bilinear(ux, uy, x + 0.5 * h * u / speed, y + 0.5 * h * v / speed, nx, ny)
            speed = np.sqrt(u * u + v * v) + 1e-12
            x += h * u / speed
            y += h * v / speed
            ix, iy = int(x + 0.5), int(y + 0.5)
            if ix < 0 or iy < 0 or ix >= nx or iy >= ny or solid[iy, ix]:
                alive = False
