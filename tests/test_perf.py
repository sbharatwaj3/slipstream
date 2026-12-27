"""Speed promises. Run these alone for honest numbers: pytest -m perf"""

from __future__ import annotations

import time

import numpy as np
import pytest

from slipstream import bench
from slipstream.aero.surrogate import default_surrogate
from slipstream.race.car import CarDesign, CarSpec
from slipstream.race.lapsim import best_strategy, simulate_lap
from slipstream.race.track import generate
from slipstream.solver.jit import HAVE_NUMBA

pytestmark = pytest.mark.perf


@pytest.mark.skipif(not HAVE_NUMBA, reason="the NumPy fallback is slower by design")
def test_live_view_beats_20_pictures_a_second_at_400_by_160() -> None:
    bench.warm_up()
    speed = bench.solver_speed(steps=300, steps_per_frame=10)
    assert speed.frames_per_second > 20
    assert speed.steps_per_second > 300


def test_a_full_lap_takes_well_under_a_second() -> None:
    track = generate(8, twist=1.0, length=6000)
    simulate_lap(CarSpec(), track)
    start = time.perf_counter()
    simulate_lap(CarSpec(), track)
    assert time.perf_counter() - start < 1.0


def test_a_whole_race_strategy_takes_under_a_second() -> None:
    track = generate(8, laps=50)
    simulate_lap(CarSpec(), track)
    start = time.perf_counter()
    best_strategy(CarSpec(), track)
    assert time.perf_counter() - start < 1.0


def test_guesses_are_instant() -> None:
    model = default_surrogate()
    start = time.perf_counter()
    for k in range(50):
        model.guess(CarDesign(rear_wing=k % 24))
    assert (time.perf_counter() - start) / 50 < 0.02
    start = time.perf_counter()
    model.mean(np.random.default_rng(1).random((1000, 7)))
    assert time.perf_counter() - start < 1.0


def test_bench_report_reads_well() -> None:
    text = bench.report()
    assert "steps per second" in text and "Lap simulation" in text
