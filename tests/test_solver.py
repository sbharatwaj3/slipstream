from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from slipstream.solver import Tunnel, TunnelConfig, analysis, kernels
from slipstream.solver.cases import cylinder_body
from slipstream.solver.jit import HAVE_NUMBA
from slipstream.solver.tunnel import Body, SolverDiverged


def box(nx: int = 40, ny: int = 32, **kw: object) -> TunnelConfig:
    base: dict[str, object] = dict(
        nx=nx, ny=ny, u0=0.0, lid_speed=0.0, floor="wall", ceiling="wall", ends="wall",
        reynolds=200.0, length=20.0, precision="f8",
    )  # fmt: skip
    return TunnelConfig(**(base | kw))  # type: ignore[arg-type]


def block(nx: int, ny: int, x0: int, x1: int, y0: int, y1: int) -> Body:
    labels = np.zeros((ny, nx), dtype=np.int64)
    labels[y0:y1, x0:x1] = 1
    return Body(labels)


def test_lattice_directions_are_consistent() -> None:
    for i in range(9):
        assert kernels.EX[kernels.OPP[i]] == -kernels.EX[i]
        assert kernels.EY[kernels.OPP[i]] == -kernels.EY[i]
        assert kernels.EX[kernels.MIRROR_Y[i]] == kernels.EX[i]
        assert kernels.EY[kernels.MIRROR_Y[i]] == -kernels.EY[i]
    assert kernels.W.sum() == pytest.approx(1)


@given(rho=st.floats(-0.1, 0.1), ux=st.floats(-0.15, 0.15), uy=st.floats(-0.15, 0.15))
def test_equilibrium_has_the_right_mass_and_momentum(rho: float, ux: float, uy: float) -> None:
    f = kernels.equilibrium(np.array([rho]), np.array([ux]), np.array([uy]))
    density, vx, vy = kernels.macros(f)
    assert density[0] == pytest.approx(1 + rho)
    assert vx[0] == pytest.approx(ux, abs=1e-12)
    assert vy[0] == pytest.approx(uy, abs=1e-12)


@given(
    seed=st.integers(0, 10_000),
    model=st.sampled_from(["bgk", "mrt"]),
    x0=st.integers(4, 20),
    width=st.integers(1, 10),
    smag=st.sampled_from([0.0, 0.17]),
)
@settings(max_examples=25)
def test_mass_is_conserved_in_a_closed_box(
    seed: int, model: str, x0: int, width: int, smag: float
) -> None:
    cfg = box(model=model, smagorinsky=smag)
    tunnel = Tunnel(cfg, block(cfg.nx, cfg.ny, x0, x0 + width, 8, 20))
    rng = np.random.default_rng(seed)
    shape = (cfg.ny, cfg.nx)
    tunnel._f[:] = kernels.equilibrium(
        0.02 * rng.standard_normal(shape), 0.03 * rng.standard_normal(shape),
        0.03 * rng.standard_normal(shape),
    )  # fmt: skip
    tunnel._f[:, tunnel.solid] = 0
    before = tunnel.mass
    tunnel.step(60)
    assert tunnel.mass == pytest.approx(before, rel=1e-12)


def test_mass_is_conserved_with_a_moving_lid() -> None:
    tunnel = Tunnel(box(lid_speed=0.1))
    before = tunnel.mass
    tunnel.step(500)
    assert tunnel.mass == pytest.approx(before, rel=1e-6)


@given(
    seed_x=st.integers(20, 60),
    diameter=st.integers(4, 16),
    model=st.sampled_from(["bgk", "mrt"]),
    precision=st.sampled_from(["f4", "f8"]),
)
@settings(max_examples=12)
def test_same_inputs_give_identical_results(
    seed_x: int, diameter: int, model: str, precision: str
) -> None:
    def run() -> tuple[np.ndarray, list[float]]:
        cfg = TunnelConfig(
            nx=120, ny=60, reynolds=800, length=diameter, model=model, precision=precision, kick=0.2
        )  # type: ignore[arg-type]
        t = Tunnel(cfg, cylinder_body(120, 60, seed_x, 30, diameter))
        t.step(150)
        return t.state(), t.drag_history

    (a, da), (b, db) = run(), run()
    assert np.array_equal(a, b)
    assert da == db


def test_reset_replays_the_same_run() -> None:
    t = Tunnel(
        TunnelConfig(nx=100, ny=50, length=10, reynolds=300), cylinder_body(100, 50, 30, 25, 10)
    )
    t.step(100)
    first = t.state()
    t.reset()
    t.step(100)
    assert np.array_equal(first, t.state())


def test_step_size_does_not_change_the_answer() -> None:
    cfg = TunnelConfig(nx=100, ny=50, length=10, reynolds=300)
    a, b = Tunnel(cfg), Tunnel(cfg)
    a.step(60)
    for _ in range(6):
        b.step(10)
    assert np.array_equal(a.state(), b.state())


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs Numba to compare against")
@pytest.mark.parametrize("model", ["bgk", "mrt"])
@pytest.mark.parametrize("floor", ["open", "slip", "wall", "moving"])
def test_numpy_fallback_matches_numba(
    model: str, floor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = TunnelConfig(
        nx=80, ny=40, length=12, reynolds=500, model=model, floor=floor, precision="f8", kick=0.1
    )  # type: ignore[arg-type]
    body = cylinder_body(80, 40, 25, 12, 10)
    body.wall_u = np.full((40, 80), 0.02)
    fast = Tunnel(cfg, body)
    fast.step(80)
    monkeypatch.setattr(kernels, "step", kernels._step_numpy)
    slow = Tunnel(cfg, body)
    slow.step(80)
    assert np.allclose(fast.state(), slow.state(), atol=1e-12)
    assert np.allclose(fast.drag_history, slow.drag_history, atol=1e-9)
    assert np.allclose(fast.averages().cell_force, slow.averages().cell_force, atol=1e-9)


def test_app_works_without_numba_installed() -> None:
    code = (
        "from slipstream.solver import Tunnel, TunnelConfig, jit\n"
        "from slipstream.solver.cases import cylinder_body\n"
        "assert not jit.HAVE_NUMBA\n"
        "t = Tunnel(TunnelConfig(nx=60, ny=30, length=8, reynolds=100),"
        " cylinder_body(60, 30, 20, 15, 8))\n"
        "t.step(20)\n"
        "print(t.drag > 0)\n"
    )
    env = os.environ | {"SLIPSTREAM_NO_NUMBA": "1"}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "True"


def test_uniform_flow_stays_uniform() -> None:
    t = Tunnel(TunnelConfig(nx=80, ny=40, precision="f8"))
    t.step(200)
    rho, ux, uy = t.fields()
    assert np.allclose(ux, t.config.u0, atol=1e-10)
    assert np.allclose(uy, 0, atol=1e-10)
    assert np.allclose(rho, 1, atol=1e-10)


def test_moving_floor_leaves_uniform_flow_alone() -> None:
    t = Tunnel(TunnelConfig(nx=80, ny=40, floor="moving", precision="f8"))
    t.step(200)
    assert np.allclose(t.fields()[1], t.config.u0, atol=2e-4)


def test_fixed_floor_grows_a_boundary_layer() -> None:
    t = Tunnel(TunnelConfig(nx=120, ny=40, floor="wall", reynolds=500, length=60))
    t.step(1200)
    ux = t.fields()[1]
    assert ux[0, 80] < 0.35 * t.config.u0
    assert ux[25, 80] > 0.9 * t.config.u0
    assert (ux[:12, 80] < 0.95 * t.config.u0).sum() >= (ux[:12, 20] < 0.95 * t.config.u0).sum()


def test_symmetric_body_has_no_lift() -> None:
    t = Tunnel(
        TunnelConfig(nx=120, ny=61, length=12, reynolds=60, precision="f8"),
        cylinder_body(120, 61, 40, 30, 12),
    )
    t.step(800)
    assert abs(t.lift) < 1e-9
    assert t.drag > 0.5


def test_flipping_the_body_flips_the_lift() -> None:
    labels = np.zeros((60, 120), dtype=np.int64)
    for k in range(20):
        labels[20 + k // 2 : 24 + k // 2, 40 + k] = 1
    cfg = TunnelConfig(nx=120, ny=60, length=20, reynolds=100, precision="f8")
    up, down = Tunnel(cfg, Body(labels)), Tunnel(cfg, Body(labels[::-1].copy()))
    up.step(300)
    down.step(300)
    assert up.lift == pytest.approx(-down.lift, abs=1e-9)
    assert up.drag == pytest.approx(down.drag, abs=1e-9)


def test_force_in_still_air_is_zero() -> None:
    cfg = box()
    t = Tunnel(cfg, block(cfg.nx, cfg.ny, 10, 20, 10, 20))
    t.step(50)
    assert t.drag == 0 and t.lift == 0


def test_momentum_exchange_matches_hand_calculation() -> None:
    """One solid cell in uniform flow: on the first step the force is known exactly."""
    cfg = TunnelConfig(nx=20, ny=20, u0=0.05, length=1, reynolds=1, precision="f8", ends="flow")
    t = Tunnel(cfg, block(20, 20, 10, 11, 10, 11))
    # Air starts balanced at speed u. A group moving along c hits and bounces, giving 2 f c.
    u = 0.05
    expected = 0.0
    for i in range(1, 9):
        cu = 3 * kernels.EX[i] * u
        f = kernels.W[i] * (cu + cu * cu / 2 - 1.5 * u * u)
        expected += 2 * f * kernels.EX[i]
    t.step(1)
    assert t.drag == pytest.approx(expected / (0.5 * u * u) / 2, rel=1e-9)


def test_part_forces_add_up() -> None:
    labels = np.zeros((60, 120), dtype=np.int64)
    labels[20:30, 40:50] = 1
    labels[32:40, 42:52] = 2
    t = Tunnel(TunnelConfig(nx=120, ny=60, length=10, reynolds=200), Body(labels, ("a", "b")))
    t.step(100)
    avg = t.averages()
    assert avg.part_force.shape == (3, 2)
    assert avg.part_force[:, 0].sum() == pytest.approx(np.mean(t.drag_history), rel=1e-6)
    assert avg.cell_force[..., 0].sum() == pytest.approx(np.mean(t.drag_history), rel=1e-6)
    assert avg.part_force[1, 0] != 0 and avg.part_force[2, 0] != 0


def test_thinner_air_is_reported_by_viscosity() -> None:
    a, b = TunnelConfig(reynolds=1000), TunnelConfig(reynolds=2000)
    assert a.viscosity == pytest.approx(2 * b.viscosity)
    assert a.tau == pytest.approx(0.5 + 3 * a.viscosity)


def test_drag_coefficient_falls_with_reynolds_for_a_streamlined_flow() -> None:
    def drag(re: float) -> float:
        t = Tunnel(
            TunnelConfig(nx=140, ny=80, length=12, reynolds=re), cylinder_body(140, 80, 45, 40, 12)
        )
        t.step(1500)
        return float(np.mean(t.drag_history[-300:]))

    assert drag(20) > drag(60)


@pytest.mark.parametrize(
    "bad",
    [dict(nx=4), dict(ny=2), dict(u0=0.9), dict(u0=-0.1), dict(reynolds=0), dict(length=-1)],
)
def test_silly_settings_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        TunnelConfig(**bad)  # type: ignore[arg-type]


def test_wrong_body_size_is_refused() -> None:
    with pytest.raises(ValueError, match="tunnel is"):
        Tunnel(TunnelConfig(nx=40, ny=30), Body(np.zeros((10, 10), dtype=np.int64)))


def test_blow_up_is_reported_in_plain_words() -> None:
    t = Tunnel(TunnelConfig(nx=60, ny=30, length=8), cylinder_body(60, 30, 20, 15, 8))
    t._f[1, 15, 30] = np.nan
    with pytest.raises(SolverDiverged, match="unstable"):
        t.step(120)


def test_settings_can_change_mid_run() -> None:
    t = Tunnel(TunnelConfig(nx=80, ny=40, length=10), cylinder_body(80, 40, 25, 20, 10))
    t.step(50)
    t.set_config(reynolds=200, floor="moving")
    t.step(50)
    assert t.steps == 100
    with pytest.raises(ValueError):
        t.set_config(nx=90)


def test_body_can_change_mid_run() -> None:
    t = Tunnel(TunnelConfig(nx=80, ny=40, length=10), cylinder_body(80, 40, 25, 20, 10))
    t.step(50)
    t.set_body(cylinder_body(80, 40, 30, 20, 6))
    t.step(50)
    assert np.isfinite(t.state()).all()


# ---- analysis ----


@given(
    freq=st.floats(0.01, 0.2), amplitude=st.floats(0.01, 5), offset=st.floats(-3, 3),
    phase=st.floats(0, 6),
)  # fmt: skip
def test_frequency_finder_recovers_a_sine(
    freq: float, amplitude: float, offset: float, phase: float
) -> None:
    n = np.arange(1200)
    found, size = analysis.dominant_frequency(
        offset + amplitude * np.sin(2 * np.pi * freq * n + phase)
    )
    assert found == pytest.approx(freq, rel=0.01)
    assert size == pytest.approx(amplitude, rel=0.2)


@pytest.mark.parametrize("signal", [np.zeros(100), np.ones(5), np.full(64, 3.3)])
def test_flat_signals_have_no_frequency(signal: np.ndarray) -> None:
    assert analysis.dominant_frequency(signal) == (0.0, 0.0)


def test_strouhal_formula() -> None:
    n = np.arange(4000)
    lift = np.sin(2 * np.pi * 0.002 * n)
    assert analysis.strouhal(lift, 0.1, 8) == pytest.approx(0.16, rel=0.01)


def test_vorticity_of_solid_rotation_is_twice_the_spin() -> None:
    y, x = np.mgrid[0:20, 0:20].astype(float)
    w = analysis.vorticity(-0.01 * y, 0.01 * x)
    assert np.allclose(w, 0.02)


def test_pressure_force_of_uniform_pressure_is_zero() -> None:
    labels = np.zeros((20, 20), dtype=np.int64)
    labels[5:10, 5:12] = 1
    fx, fy = analysis.pressure_force(np.full((20, 20), 1.05), labels, 0.1, 5)
    assert fx == pytest.approx(0, abs=1e-12) and fy == pytest.approx(0, abs=1e-12)


def test_pressure_force_points_away_from_high_pressure() -> None:
    labels = np.zeros((20, 20), dtype=np.int64)
    labels[5:15, 8:12] = 1
    rho = np.ones((20, 20))
    rho[:, :8] = 1.03
    fx, _ = analysis.pressure_force(rho, labels, 0.1, 10)
    # pressure 0.01 on 10 cells, divided by 0.5 * 0.1**2 * 10
    assert fx == pytest.approx(0.01 * 10 / (0.5 * 0.01 * 10))


def test_pressure_coefficient_is_one_when_air_stops() -> None:
    u = 0.1
    assert analysis.pressure_coefficient(np.array([1 + 1.5 * u * u]), u)[0] == pytest.approx(1)


def test_wake_measures() -> None:
    ux = np.full((10, 10), 0.1)
    ux[3:6, 7] = 0.02
    ux[4, 8] = -0.01
    solid = np.zeros((10, 10), dtype=bool)
    assert analysis.wake_height(ux, solid, 0.1, 7) == 3
    assert analysis.recirculation_area(ux, solid) == 1


@pytest.mark.parametrize("angle", [20, 35])
def test_nasty_shapes_at_extreme_speed_stay_stable(angle: int) -> None:
    """A thin tilted plate over a pole beside a moving floor, in very thin air."""
    ny, nx = 160, 400
    ys, xs = np.mgrid[0:ny, 0:nx]
    a, x, y = np.radians(angle), xs - 120, ys - 60
    along, across = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    labels = ((abs(along) < 40) & (abs(across) < 2)).astype(np.int64)
    labels[(xs - 120) ** 2 + (ys - 14) ** 2 <= 144] = 2
    t = Tunnel(TunnelConfig(reynolds=100_000, floor="moving"), Body(labels, ("plate", "pole")))
    t.step(5000)
    _, ux, uy = t.fields()
    assert np.hypot(ux, uy).max() < 0.45


def test_no_checkerboard_ripples_in_thin_air() -> None:
    """Undisturbed air ahead of the body must stay smooth."""
    t = Tunnel(TunnelConfig(reynolds=30_000, length=48), cylinder_body(400, 160, 124, 80, 48))
    t.step(3000)
    ahead = t.fields()[1][:, 5:50] / t.config.u0
    ripple = np.abs(np.diff(ahead, 2, axis=0)).mean() + np.abs(np.diff(ahead, 2, axis=1)).mean()
    assert ripple < 0.006


def test_heat_flux_rate_slides_smoothly() -> None:
    rates = [kernels.heat_flux_rate(t) for t in np.linspace(0.5001, 1.0, 200)]
    assert all(0 < r < 2 for r in rates)
    assert np.abs(np.diff(rates[20:])).max() < 0.1
    # The exact "magic" value for thick air: 1 / (1/2 + 3/16 / (tau - 1/2))
    assert kernels.heat_flux_rate(1.0) == pytest.approx(1 / (0.5 + 0.375))
