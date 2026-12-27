from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import Executor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from slipstream.aero.runner import RunCancelled
from slipstream.optimize import pareto, shape_opt
from slipstream.optimize.cmaes import CMAES
from slipstream.shapes import library
from slipstream.shapes.scene import Setup
from slipstream.shapes.shape import Shape


class Inline(Executor):
    """Runs jobs right here instead of in other processes."""

    def __init__(self, fake: Callable[[Shape], Any] | None = None) -> None:
        self.fake = fake

    def map(self, fn: Any, *items: Iterable[Any], **_: Any) -> Any:  # type: ignore[override]
        return [self.fake(job[0]) if self.fake else fn(job) for job in items[0]]


@pytest.mark.parametrize(
    ("name", "f"),
    [
        ("bowl", lambda x: ((x - 0.3) ** 2).sum()),
        ("long valley", lambda x: ((x - 0.3) ** 2 * [1, 100, 10, 1000]).sum()),
        (
            "bent valley",
            lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2 + (x[2:] ** 2).sum(),
        ),
    ],
)
def test_cmaes_finds_the_bottom(name: str, f: Callable[[np.ndarray], float]) -> None:
    es = CMAES(np.zeros(4), 0.3, seed=2, population=12)
    for _ in range(300):
        x = es.ask()
        es.tell(x, np.array([f(v) for v in x]))
    assert f(es.mean) < 1e-6


def test_cmaes_repeats_with_the_same_seed_and_survives_nan() -> None:
    a, b = CMAES(np.zeros(3), 0.1, seed=5), CMAES(np.zeros(3), 0.1, seed=5)
    for es in (a, b):
        for _ in range(5):
            x = es.ask()
            s = (x**2).sum(axis=1)
            s[0] = np.nan
            es.tell(x, s)
    assert np.array_equal(a.mean, b.mean) and np.isfinite(a.mean).all()


def test_cmaes_refuses_nonsense() -> None:
    with pytest.raises(ValueError):
        CMAES(np.zeros(0), 0.1)
    with pytest.raises(ValueError):
        CMAES(np.zeros(2), 0)


POINTS = st.lists(st.tuples(st.floats(0, 1), st.floats(-1, 1)), min_size=1, max_size=40)


@given(POINTS)
def test_nothing_beats_a_design_on_the_front(points: list[tuple[float, float]]) -> None:
    drag, down = [p[0] for p in points], [p[1] for p in points]
    best = pareto.front(drag, down)
    assert best
    for k in best:
        assert pareto.dominated_by(k, drag, down) == []
    for k in set(range(len(points))) - set(best):
        same = any(points[k] == points[j] for j in best)
        assert same or pareto.dominated_by(k, drag, down)
    assert [drag[k] for k in best] == sorted(drag[k] for k in best)


def test_front_by_hand() -> None:
    assert pareto.front([1, 2, 3, 2.5], [1, 3, 2, 4]) == [0, 1, 3]
    assert pareto.front([], []) == []
    with pytest.raises(ValueError):
        pareto.front([1], [1, 2])


def fake_result(shape: Shape) -> Any:
    """Pretend drag is lowest when every point sits 0.01 above where it started."""
    from tests.test_aero import fake

    start = library.teardrop().array[:, 1]
    miss = float(((shape.array[:, 1] - start - 0.01) ** 2).sum())
    return fake(0.1 + 50 * miss, -0.1 - shape.array[2, 1])


def test_optimizer_improves_and_never_gets_worse() -> None:
    seen: list[int] = []
    report = shape_opt.optimize(
        library.teardrop(), Setup(), shape_opt.Goal("least_drag"), generations=15, step=0.01,
        pool=Inline(fake_result), on_attempt=lambda a: seen.append(a.number),
    )  # fmt: skip
    line = report.best_so_far()
    assert line == sorted(line, reverse=True)
    assert report.best.score < report.first.score - 0.01
    assert report.best.shape.valid
    assert seen == list(range(1 + 15 * 8)) and len(report.attempts) == len(seen)


def test_optimizer_with_the_real_tunnel() -> None:
    setup = Setup(nx=100, ny=50, reynolds=300, size=0.25)
    report = shape_opt.optimize(
        library.teardrop(), setup, shape_opt.Goal("least_drag"), generations=2, population=4,
        pool=Inline(),
    )  # fmt: skip
    assert len(report.attempts) == 9 and report.best.score <= report.first.score


def test_optimizer_in_worker_processes() -> None:
    setup = Setup(nx=80, ny=40, reynolds=300, size=0.25)
    with shape_opt.make_pool(2) as pool:
        report = shape_opt.optimize(
            library.teardrop(), setup, shape_opt.Goal(), generations=1, population=4, pool=pool
        )
    inline = shape_opt.optimize(
        library.teardrop(), setup, shape_opt.Goal(), generations=1, population=4, pool=Inline()
    )
    assert [a.score for a in report.attempts] == [a.score for a in inline.attempts]


def test_optimizer_can_be_stopped() -> None:
    with pytest.raises(RunCancelled):
        shape_opt.optimize(library.teardrop(), Setup(), shape_opt.Goal(),
                           pool=Inline(fake_result), cancelled=lambda: True)  # fmt: skip


def test_drag_cap_is_enforced() -> None:
    from tests.test_aero import fake

    goal = shape_opt.Goal("most_downforce", drag_cap=0.2)
    assert goal.score(fake(0.19, -0.1)) < goal.score(fake(0.21, -2.0))
    assert "under 0.200" in goal.words()
    assert shape_opt.Goal("best_ratio").score(fake(0.1, -0.4)) == pytest.approx(-4)


def test_optimizer_refuses_hopeless_starts() -> None:
    bow = Shape("bow", ((0, 0), (1, 0.5), (1, 0), (0, 0.5)))
    with pytest.raises(ValueError):
        shape_opt.optimize(bow, Setup(), shape_opt.Goal(), pool=Inline())
    with pytest.raises(ValueError, match="corners"):
        shape_opt.optimize(library.airfoil("0012"), Setup(), shape_opt.Goal(), pool=Inline())


def test_impossible_guesses_do_not_stop_the_search() -> None:
    assert (
        shape_opt.evaluate((replace(library.teardrop(), points=((0, 0), (1, 1))), Setup())) is None
    )


def test_worker_processes_start_while_the_app_owns_the_screen(tmp_path: Path) -> None:
    """Textual swaps sys.stderr for an object whose fileno() is -1; workers must still start."""
    script = tmp_path / "go.py"
    script.write_text(
        "import io, sys\n"
        "from slipstream.optimize.shape_opt import make_pool\n"
        "class Hidden(io.StringIO):\n"
        "    def fileno(self):\n"
        "        return -1\n"
        "if __name__ == '__main__':\n"
        "    sys.stderr = Hidden()\n"
        "    with make_pool(1) as pool:\n"
        "        print(list(pool.map(abs, [-3, 4])))\n"
    )
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "[3, 4]"


def test_windows_never_starts_the_unix_only_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[int] = []
    monkeypatch.setattr(shape_opt.resource_tracker, "ensure_running", lambda: started.append(1))
    monkeypatch.setattr(sys, "platform", "win32")
    shape_opt.make_pool(1).shutdown()
    assert started == []
