"""Speed checks: solver steps per second, picture speed and lap sim time."""

from __future__ import annotations

import time
from dataclasses import dataclass

from slipstream.shapes.library import hatchback
from slipstream.shapes.scene import car_setup, rasterise
from slipstream.solver import Tunnel
from slipstream.solver.jit import HAVE_NUMBA
from slipstream.viz.flow import Smoke, render_tunnel


@dataclass(frozen=True)
class SolverSpeed:
    steps_per_second: float
    million_cells_per_second: float
    frames_per_second: float


def demo_tunnel() -> Tunnel:
    """The standard 400 x 160 benchmark: a hatchback on a moving floor."""
    setup = car_setup()
    return Tunnel(setup.tunnel_config(), rasterise(hatchback().parts(), setup))


def warm_up() -> None:
    """Compile (or load from cache) every fast routine once."""
    lap_seconds()
    tunnel = demo_tunnel()
    tunnel.step(2)
    smoke = Smoke(400, 160)
    _, ux, uy = tunnel.fields()
    smoke.advance(ux, uy, tunnel.solid, 4)
    render_tunnel(tunnel, "streamlines", 100, 20)
    render_tunnel(tunnel, "smoke", 100, 20, smoke=smoke)


def solver_speed(steps: int = 400, steps_per_frame: int = 20) -> SolverSpeed:
    """Raw solver speed, and pictures per second with the solver running in between."""
    from slipstream.ui.frameview import frame_strips

    tunnel = demo_tunnel()
    tunnel.step(5)
    start = time.perf_counter()
    tunnel.step(steps)
    took = time.perf_counter() - start
    frames = max(5, steps // steps_per_frame)
    start = time.perf_counter()
    for _ in range(frames):
        tunnel.step(steps_per_frame)
        frame_strips(render_tunnel(tunnel, "speed", 200, 40))
    per_frame = (time.perf_counter() - start) / frames
    cells = tunnel.config.nx * tunnel.config.ny
    return SolverSpeed(steps / took, steps * cells / took / 1e6, 1 / per_frame)


def lap_seconds() -> float:
    """Time for one full lap simulation, averaged over a few laps."""
    from slipstream.race.car import CarSpec
    from slipstream.race.lapsim import simulate_lap
    from slipstream.race.track import generate

    track = generate(3)
    simulate_lap(CarSpec(), track)
    start = time.perf_counter()
    for k in range(10):
        simulate_lap(CarSpec(drag_area=1 + k / 100), track)
    return (time.perf_counter() - start) / 10


def report() -> str:
    speed = solver_speed()
    engine = "Numba (fast)" if HAVE_NUMBA else "NumPy fallback (slower)"
    return "\n".join(
        [
            f"Engine:          {engine}",
            "Grid:            400 x 160 cells",
            f"Solver:          {speed.steps_per_second:,.0f} steps per second",
            f"                 {speed.million_cells_per_second:,.0f} million cells per second",
            f"Pictures:        {speed.frames_per_second:,.0f} per second at 20 steps each",
            f"Lap simulation:  {lap_seconds() * 1000:,.1f} milliseconds",
        ]
    )
