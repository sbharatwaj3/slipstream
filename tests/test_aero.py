from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from slipstream.aero import runner, slices, why
from slipstream.aero.lab import Lab
from slipstream.aero.runner import AeroResult, FlowPicture
from slipstream.aero.surrogate import default_surrogate, load_dataset
from slipstream.aero.sweep import SweepPoint, angles, find_stall, sweep
from slipstream.race.car import CarDesign
from slipstream.shapes import library
from slipstream.shapes.scene import Setup
from slipstream.store.db import Store

SMALL = Setup(nx=160, ny=70, reynolds=1500)


def fake(drag: float = 0.1, lift: float = 0.0, **kw: float) -> AeroResult:
    base = dict(
        pressure_drag=drag * 0.6, friction_drag=drag * 0.4, lift_wobble=0.0, strouhal=0.0,
        balance=0.5, wake_height=0.1, recirculation=0.0, steps=100,
    )  # fmt: skip
    return AeroResult(drag=drag, lift=lift, **(base | kw))  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def wing() -> tuple[AeroResult, FlowPicture]:
    return runner.run_shape(library.airfoil("4412"), replace(SMALL, angle=6))


def test_a_wing_lifts_and_an_upside_down_wing_pushes_down(
    wing: tuple[AeroResult, FlowPicture],
) -> None:
    # Flip the whole experiment: shape upside down and nose down instead of up.
    down, _ = runner.run_shape(library.airfoil("4412", inverted=True), replace(SMALL, angle=-6))
    assert wing[0].lift > 0.1
    assert down.downforce == pytest.approx(wing[0].lift, rel=0.15)


def test_same_run_gives_the_same_numbers(wing: tuple[AeroResult, FlowPicture]) -> None:
    again, _ = runner.run_shape(library.airfoil("4412"), replace(SMALL, angle=6))
    assert again == wing[0]


def test_drag_splits_into_pressure_and_friction(wing: tuple[AeroResult, FlowPicture]) -> None:
    r = wing[0]
    assert r.pressure_drag + r.friction_drag == pytest.approx(r.drag)
    assert 0 < r.friction_drag < r.drag


def test_a_brick_drags_more_than_a_teardrop() -> None:
    setup = replace(SMALL, size=0.2)
    brick, _ = runner.run_shape(library.brick(), setup)
    drop, _ = runner.run_shape(library.teardrop(), setup)
    assert brick.drag > 1.5 * drop.drag
    assert brick.wake_height > drop.wake_height


def test_progress_reaches_the_end() -> None:
    seen: list[float] = []
    runner.run_shape(library.teardrop(), SMALL, settle=100, steps=100, progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_broken_shapes_are_refused() -> None:
    from slipstream.shapes.shape import Shape

    with pytest.raises(ValueError, match="crosses"):
        runner.run_shape(Shape("bow", ((0, 0), (1, 0.5), (1, 0), (0, 0.5)), smooth=False), SMALL)


def test_run_key_notices_every_change() -> None:
    parts = library.teardrop().parts()
    keys = {
        runner.run_key(parts, SMALL, 10, 10),
        runner.run_key(parts, SMALL, 10, 11),
        runner.run_key(parts, replace(SMALL, angle=1), 10, 10),
        runner.run_key(library.brick().parts(), SMALL, 10, 10),
    }
    assert len(keys) == 4


def test_results_survive_saving(wing: tuple[AeroResult, FlowPicture]) -> None:
    assert AeroResult.from_dict(wing[0].to_dict()) == wing[0]


# ---- lab cache ---------------------------------------------------------------------


def test_lab_remembers_runs(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store()
    lab = Lab(store)
    setup = Setup(nx=80, ny=40, reynolds=500)
    first = lab.quick(library.teardrop(), setup)
    calls = []
    real = runner.run
    monkeypatch.setattr(runner, "run", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert lab.quick(library.teardrop(), setup) == first and not calls
    assert Lab(store).run_shape(library.teardrop(), setup, need_picture=True)[1] is not None
    assert calls == [1]
    store.close()


def test_testing_a_car_teaches_the_fast_model(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store()
    lab = Lab(store)
    design = CarDesign(rear_wing=17, tail=0.9)
    before = lab.guess(design)
    result = fake(drag=before.drag + 0.05, lift=-(before.downforce + 0.1), balance=0.5)
    monkeypatch.setattr(runner, "run", lambda *a, **k: (result, None))
    assert lab.car_tested(design) is None
    lab.run_car(design)
    assert lab.car_tested(design) == result
    after = lab.guess(design)
    assert abs(after.drag - result.drag) < 0.35 * 0.05
    assert abs(after.downforce - result.downforce) < 0.35 * 0.1
    assert after.downforce_error < before.downforce_error
    store.close()


# ---- surrogate -----------------------------------------------------------------------------


def test_surrogate_is_accurate_on_cars_it_never_saw() -> None:
    x, y, train, _ = load_dataset()
    assert (~train).sum() >= 30
    model = default_surrogate()
    guess = model.mean(x[~train])
    real = y[~train]
    for k, limit in ((0, 0.8), (1, 0.6)):
        r2 = (
            1
            - ((guess[:, k] - real[:, k]) ** 2).sum()
            / ((real[:, k] - real[:, k].mean()) ** 2).sum()
        )
        assert r2 > limit
    assert np.abs(guess[:, 0] / real[:, 0] - 1).mean() < 0.08


def test_surrogate_error_bars_are_honest() -> None:
    x, y, train, theta = load_dataset()
    mean, error = default_surrogate().predict(x[~train])
    noise = np.exp(theta[:, -1])
    for k in range(2):
        spread = np.sqrt(error[:, k] ** 2 + noise[k] * default_surrogate()._models[k][4])
        assert (np.abs(mean[:, k] - y[~train][:, k]) < 2.5 * spread).mean() > 0.85


@given(st.lists(st.floats(0, 1), min_size=7, max_size=7))
@settings(max_examples=60)
def test_surrogate_is_always_sensible(v: list[float]) -> None:
    g = default_surrogate().guess(CarDesign.from_vector(np.array(v)))
    assert 0.05 < g.drag < 1.0 and -1.5 < g.downforce < 1.8
    assert g.drag_error >= 0


def test_surrogate_knows_the_basics() -> None:
    model = default_surrogate()
    flat, steep = CarDesign(rear_wing=0), CarDesign(rear_wing=16)
    assert model.guess(steep).downforce > model.guess(flat).downforce
    assert model.guess(steep).drag > model.guess(flat).drag
    assert (
        model.guess(CarDesign(body_height=0.23)).drag
        > model.guess(CarDesign(body_height=0.15)).drag
    )


# ---- sweeps and stall ------------------------------------------------------------------------


def test_angle_lists() -> None:
    assert angles(-5, 20, 5) == [-5, 0, 5, 10, 15, 20]
    assert angles(0, 1, 0.4) == [0, 0.4, 0.8, 1]
    with pytest.raises(ValueError):
        angles(5, 0, 1)
    with pytest.raises(ValueError):
        angles(0, 5, 0)


def points(lift: list[float], drag: list[float]) -> list[SweepPoint]:
    return [
        SweepPoint(2.0 * k, fake(d, li)) for k, (li, d) in enumerate(zip(lift, drag, strict=True))
    ]


def test_sharp_stall_is_found() -> None:
    s = find_stall(points([0, 0.3, 0.6, 0.9, 0.6, 0.5], [0.05, 0.05, 0.06, 0.07, 0.2, 0.3]))
    assert s.kind == "sharp" and s.angle == 6


def test_gentle_stall_is_found() -> None:
    s = find_stall(points([0, 0.3, 0.6, 0.7, 0.75, 0.8], [0.05, 0.05, 0.06, 0.09, 0.13, 0.2]))
    assert s.kind == "gentle" and s.angle == 8


def test_no_stall_and_too_few_points() -> None:
    assert find_stall(points([0, 0.3, 0.6, 0.9], [0.05] * 4)).kind == "none"
    assert "Not enough" in find_stall(points([0, 1], [0.1, 0.1])).message


def test_sweep_visits_every_angle_in_order() -> None:
    seen: list[float] = []
    out = sweep(
        library.airfoil("0012"), Setup(), [0, 5, 10], lambda s, c: fake(0.1, c.angle / 10),
        lambda p: seen.append(p.angle),
    )  # fmt: skip
    assert seen == [0, 5, 10] and [p.result.lift for p in out] == [0, 0.5, 1]


def test_real_sweep_shows_more_lift_with_angle_then_rising_drag() -> None:
    out = sweep(
        library.airfoil("0012"), replace(SMALL, nx=200, ny=100), [0, 6, 12, 18],
        lambda s, c: runner.run_shape(s, c)[0],
    )  # fmt: skip
    lift = [p.result.lift for p in out]
    drag = [p.result.drag for p in out]
    assert lift[0] == pytest.approx(0, abs=0.08)
    assert lift[2] > lift[1] > lift[0]
    assert drag[3] > 2 * drag[0]


# ---- explanations --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "words"),
    [
        (fake(1.0, pressure_drag=0.9), "sucked backwards"),
        (fake(1.0, pressure_drag=0.6), "a mix"),
        (fake(1.0, pressure_drag=0.2), "slippery"),
        (fake(1.0, wake_height=0.4), "trail behind it is tall"),
        (fake(1.0, wake_height=0.01), "thin"),
        (fake(1.0, lift=0.5), "lift"),
        (fake(1.0, lift=-0.5, balance=0.9), "near the tail"),
        (fake(1.0, lift=-0.5, balance=0.1), "near the nose"),
        (fake(1.0), "almost no force"),
        (fake(1.0, strouhal=0.2, lift_wobble=0.3), "wobbling"),
    ],
)
def test_why_says_the_right_thing(result: AeroResult, words: str) -> None:
    assert words in " ".join(why.why_result(result))


def test_why_better_explains_change() -> None:
    text = " ".join(why.why_better(fake(0.2, wake_height=0.3), fake(0.1, -0.2, wake_height=0.1)))
    assert "down 50%" in text and "Downforce went up" in text and "shorter" in text
    assert "same" in " ".join(why.why_better(fake(), fake()))


def test_drag_sources_add_up_to_the_total() -> None:
    result, picture = runner.run(
        CarDesign().parts(), CarDesign().setup(nx=200, ny=80), settle=600, steps=600
    )
    sources = why.drag_sources(result, picture)
    assert sum(s.share for s in sources) == pytest.approx(1, abs=0.02)
    assert [s.drag for s in sources] == sorted((s.drag for s in sources), reverse=True)
    names = {s.name for s in sources}
    assert {"rear wing", "front wing", "body tail"} <= names
    report = "\n".join(why.tunnel_report(result, picture, "Test car"))
    assert "Where the drag comes from" in report and "What to try next" in report


def test_optimizer_story() -> None:
    a, b = fake(0.2), fake(0.1)
    assert "nothing beat" in why.why_optimizer(a, a, 10, "be fast")[0]
    assert "Tried 10" in why.why_optimizer(a, b, 10, "be fast")[0]


@pytest.mark.parametrize(
    ("new", "word"), [(90.0, "quicker"), (92.0, "slower"), (91.0, "unchanged")]
)
def test_lap_comparison(new: float, word: str) -> None:
    assert word in why.compare_lap(91.0, new)


# ---- 3D slices --------------------------------------------------------------------------------------


def test_slices_taper_twist_and_add_up() -> None:
    wing = slices.Wing3D(library.airfoil("4412"), slices=4, taper=0.5, twist=-4, angle=8)
    stations = wing.stations()
    assert stations[0][1] > stations[-1][1] and stations[0][2] > stations[-1][2]
    seen: list[Setup] = []

    def run(shape: object, setup: Setup) -> tuple[AeroResult, FlowPicture]:
        seen.append(setup)
        return fake(0.1, setup.angle / 10), None  # type: ignore[return-value]

    out = slices.run_slices(wing, Setup(), run)
    assert len(out.slices) == 4
    assert seen[0].size > seen[-1].size and seen[0].reynolds > seen[-1].reynolds
    assert 0 < out.tip_loss < 0.5
    assert out.drag > 0.1  # leaking tips cost extra drag


@pytest.mark.parametrize("bad", [dict(slices=1), dict(slices=99), dict(taper=0.0)])
def test_bad_wings_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        slices.Wing3D(library.airfoil("0012"), **bad)  # type: ignore[arg-type]


def test_slice_stack_draws(wing: tuple[AeroResult, FlowPicture]) -> None:
    items = [slices.SliceResult(p, 1, 0, *wing) for p in (0.2, 0.5, 0.8)]
    frame = slices.stack_frame(items, 90, 30, "rainbow")
    assert (frame.width, frame.height) == (90, 30)
    assert "80% out" in frame.plain() and "20% out" in frame.plain()
    assert slices.stack_frame([], 20, 5, "rainbow").height == 5
