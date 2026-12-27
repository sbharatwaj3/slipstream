"""Let the computer nudge a shape's control points until it does better in the tunnel."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing import get_context, resource_tracker
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from slipstream.aero.runner import AeroResult, RunCancelled, run_shape
from slipstream.optimize.cmaes import CMAES
from slipstream.shapes.scene import Setup
from slipstream.shapes.shape import Shape
from slipstream.solver.jit import set_threads
from slipstream.solver.tunnel import SolverDiverged

Array = NDArray[Any]
GoalKind = Literal["least_drag", "most_downforce", "best_ratio"]
BAD = 1e3


@dataclass(frozen=True)
class Goal:
    """What "better" means. ``drag_cap`` is a drag coefficient the design must stay under."""

    kind: GoalKind = "least_drag"
    drag_cap: float | None = None

    def score(self, result: AeroResult) -> float:
        """Lower is better."""
        if self.kind == "least_drag":
            value = result.drag
        elif self.kind == "most_downforce":
            value = -result.downforce
        else:
            value = -result.downforce / max(result.drag, 1e-6)
        if self.drag_cap is not None and result.drag > self.drag_cap:
            value += 5.0 + 50.0 * (result.drag - self.drag_cap)
        return value

    def words(self) -> str:
        text = {
            "least_drag": "slip through the air with the least drag",
            "most_downforce": "make the most downforce",
            "best_ratio": "get the most downforce for each unit of drag",
        }[self.kind]
        if self.drag_cap is not None:
            text += f" while keeping drag under {self.drag_cap:.3f}"
        return text


@dataclass(frozen=True)
class Attempt:
    """One shape the optimizer tried."""

    number: int
    generation: int
    shape: Shape
    score: float
    result: AeroResult | None


@dataclass
class OptimizeReport:
    goal: Goal
    first: Attempt
    best: Attempt
    attempts: list[Attempt] = field(default_factory=list)

    def best_so_far(self) -> list[float]:
        """Best score after each attempt, for the progress chart."""
        out: list[float] = []
        for a in self.attempts:
            out.append(min(out[-1], a.score) if out else a.score)
        return out


def quick_setup(setup: Setup) -> Setup:
    """A coarser, faster grid for the many trial runs."""
    return replace(setup, nx=240, ny=96)


def deform(shape: Shape, offsets: Array) -> Shape:
    """Shift each control point up or down. The overall length never changes."""
    pts = tuple(
        (x, round(float(np.clip(y + dy, -0.4, 1.2)), 6))
        for (x, y), dy in zip(shape.points, offsets, strict=True)
    )
    return replace(shape, points=pts)


def evaluate(job: tuple[Shape, Setup]) -> AeroResult | None:
    """Run one trial shape. Impossible shapes come back as None."""
    shape, setup = job
    if shape.problems():
        return None
    try:
        return run_shape(shape, setup)[0]
    except SolverDiverged:
        return None


def make_pool(workers: int | None = None) -> ProcessPoolExecutor:
    """Separate worker processes, one solver thread each."""
    count = workers or max(1, min(8, os.cpu_count() or 1))
    # While the app is on screen, sys.stderr is a stand-in with no real file behind it,
    # and Python's process helper refuses to start with that. Lend it the real one.
    # Windows has no such helper (and starting it there is an error).
    if sys.platform != "win32":
        with contextlib.redirect_stderr(sys.__stderr__):
            resource_tracker.ensure_running()
    return ProcessPoolExecutor(
        count, mp_context=get_context("spawn"), initializer=set_threads, initargs=(1,)
    )


def optimize(
    shape: Shape, setup: Setup, goal: Goal, *, generations: int = 8, population: int = 8,
    step: float = 0.02, seed: int = 1, pool: Executor | None = None,
    on_attempt: Callable[[Attempt], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> OptimizeReport:  # fmt: skip
    """Search for a better shape with CMA-ES. The result is never worse than the start."""
    if not shape.smooth and len(shape.points) > 24:
        raise ValueError("this shape has too many corners to optimise; use a spline shape")
    problems = shape.problems()
    if problems:
        raise ValueError(" ".join(problems))
    own_pool = make_pool() if pool is None else None
    workers: Executor = own_pool or pool  # type: ignore[assignment]
    try:

        def trial(shapes: Sequence[Shape]) -> Iterable[AeroResult | None]:
            return workers.map(evaluate, [(s, setup) for s in shapes])

        start = next(iter(trial([shape])))
        if start is None:
            raise ValueError("the starting shape made the air unstable; try a smoother one")
        first = Attempt(0, 0, shape, goal.score(start), start)
        report = OptimizeReport(goal, first, first, [first])
        if on_attempt:
            on_attempt(first)
        search = CMAES(np.zeros(len(shape.points)), step, population=population, seed=seed)
        for generation in range(1, generations + 1):
            guesses = search.ask()
            shapes = [deform(shape, g) for g in guesses]
            scores = []
            for candidate, result in zip(shapes, trial(shapes), strict=True):
                if cancelled():
                    raise RunCancelled
                score = BAD if result is None else goal.score(result)
                scores.append(score)
                attempt = Attempt(len(report.attempts), generation, candidate, score, result)
                report.attempts.append(attempt)
                if score < report.best.score:
                    report.best = attempt
                if on_attempt:
                    on_attempt(attempt)
            search.tell(guesses, np.array(scores))
        return report
    finally:
        if own_pool is not None:
            own_pool.shutdown(wait=False, cancel_futures=True)
