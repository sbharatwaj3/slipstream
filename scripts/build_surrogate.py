"""Blow air over a few hundred cars and save the answers for the fast surrogate model.

Takes about ten minutes on four cores. Only needed if the car geometry or the solver
changes. Run it from the project folder: python scripts/build_surrogate.py
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import qmc

from slipstream.aero.runner import run
from slipstream.aero.surrogate import fit_theta
from slipstream.race.car import DIALS, CarDesign

OUT = Path(__file__).parents[1] / "src/slipstream/data/car_aero.npz"
TRAIN, HELD_OUT = 240, 40


def measure(vector: list[float]) -> list[float]:
    design = CarDesign.from_vector(np.array(vector))
    result, _ = run(design.parts(), design.setup())
    return [*design.vector(), result.drag, result.downforce, result.balance]


def main() -> None:
    count = TRAIN + HELD_OUT
    points = qmc.Sobol(len(DIALS), seed=7).random(512)[:count]
    points[0] = CarDesign().vector()
    start = time.time()
    rows = []
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        for k, row in enumerate(pool.map(measure, points.tolist()), 1):
            rows.append(row)
            if k % 20 == 0:
                print(f"{k}/{count} cars, {time.time() - start:.0f} s", file=sys.stderr, flush=True)
    data = np.array(rows)
    n = len(DIALS)
    x, y, train = data[:, :n], data[:, n:], np.arange(count) < TRAIN
    theta = fit_theta(x[train], y[train])
    np.savez_compressed(OUT, x=x, y=y, train=train, theta=theta)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
