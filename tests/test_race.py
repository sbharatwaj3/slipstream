from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from slipstream.aero.surrogate import default_surrogate
from slipstream.race import campaign, chase, daily, lapsim, season, track
from slipstream.race.car import (
    DIALS,
    CarDesign,
    CarSpec,
    cooling_power,
    full_size_areas,
    spec_from_aero,
    usable_downforce,
)  # fmt: skip
from slipstream.race.state import (
    UPGRADES,
    Budget,
    GameState,
    NotEnough,
    apply_upgrades,
)  # fmt: skip

SPECS = st.builds(
    CarSpec, drag_area=st.floats(0.5, 2.5), downforce_area=st.floats(-0.5, 6),
    mass=st.floats(600, 1000), power=st.floats(200_000, 800_000), grip=st.floats(0.9, 2.0),
)  # fmt: skip
TRACKS = st.builds(track.generate, st.integers(0, 30), twist=st.sampled_from([0.0, 0.5, 1.0]))
VECTORS = st.lists(st.floats(0, 1), min_size=7, max_size=7).map(np.array)


def aero(design: CarDesign) -> tuple[float, float, float]:
    g = default_surrogate().guess(design)
    return g.drag, g.downforce, g.balance


# ---- lap sim against hand sums ------------------------------------------------------


def test_corner_speed_without_aero_by_hand() -> None:
    spec = CarSpec(downforce_area=0, grip=1.5)
    assert lapsim.corner_speed(spec, 50) == pytest.approx(math.sqrt(1.5 * 9.81 * 50))


def test_corner_speed_with_downforce_by_hand() -> None:
    # m v^2 / r = mu (m g + q ClA) with mu 1.5, m 700, r 80, rho 1.2, ClA 3
    spec = CarSpec(downforce_area=3, grip=1.5, mass=700)
    v2 = 1.5 * 700 * 9.81 / (700 / 80 - 1.5 * 0.5 * 1.2 * 3)
    assert lapsim.corner_speed(spec, 80, 1.2) == pytest.approx(math.sqrt(v2))


def test_big_downforce_makes_wide_corners_flat_out() -> None:
    assert lapsim.corner_speed(CarSpec(downforce_area=5), 500) == math.inf
    with pytest.raises(ValueError):
        lapsim.corner_speed(CarSpec(), 0)


def test_top_speed_by_hand() -> None:
    spec = CarSpec(power=500_000, drag_area=1.0)
    assert lapsim.top_speed(spec, 1.25) == pytest.approx((1_000_000 / 1.25) ** (1 / 3))


def circle(radius: float) -> track.Track:
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    pts = tuple((radius * math.cos(t), radius * math.sin(t)) for t in a)
    return track.Track("Circle", pts)


def test_a_circle_is_driven_at_the_corner_limit() -> None:
    spec = CarSpec(downforce_area=0, drag_area=0.3, power=800_000)
    lap = lapsim.simulate_lap(spec, circle(100))
    limit = lapsim.corner_speed(spec, 100)
    # A touch below the limit, because some grip is needed to hold speed against drag.
    assert 0.95 * limit < lap.average_speed <= limit * 1.001
    assert lap.time == pytest.approx(2 * math.pi * 100 / lap.average_speed, rel=0.01)


def test_a_huge_circle_is_driven_at_top_speed() -> None:
    spec = CarSpec(downforce_area=3)
    lap = lapsim.simulate_lap(spec, circle(3000), density=1.2)
    assert lap.top_speed == pytest.approx(lapsim.top_speed(spec, 1.2), rel=0.01)


@given(spec=SPECS, course=TRACKS, more=st.floats(0.001, 1.0))
@settings(max_examples=120)
def test_lap_time_never_improves_when_drag_rises(
    spec: CarSpec, course: track.Track, more: float
) -> None:
    draggier = replace(spec, drag_area=spec.drag_area + more)
    a, b = lapsim.simulate_lap(spec, course).time, lapsim.simulate_lap(draggier, course).time
    assert b >= a - 1e-9


@given(spec=SPECS, course=TRACKS, more=st.floats(0.001, 2.0))
@settings(max_examples=120)
def test_downforce_never_makes_a_lap_slower(
    spec: CarSpec, course: track.Track, more: float
) -> None:
    grippier = replace(spec, downforce_area=spec.downforce_area + more)
    a, b = lapsim.simulate_lap(spec, course).time, lapsim.simulate_lap(grippier, course).time
    assert b <= a + 1e-9


@given(spec=SPECS, more=st.floats(0, 3), radius=st.floats(12, 1000), rho=st.floats(0.7, 1.3))
def test_downforce_never_makes_cornering_slower(
    spec: CarSpec, more: float, radius: float, rho: float
) -> None:
    grippier = replace(spec, downforce_area=spec.downforce_area + more)
    assert lapsim.corner_speed(grippier, radius, rho) >= lapsim.corner_speed(spec, radius, rho)


@given(spec=SPECS, course=TRACKS, extra=st.floats(1, 100_000))
@settings(max_examples=40)
def test_more_power_never_hurts(spec: CarSpec, course: track.Track, extra: float) -> None:
    a = lapsim.simulate_lap(spec, course).time
    b = lapsim.simulate_lap(replace(spec, power=spec.power + extra), course).time
    assert b <= a + 1e-9


@given(spec=SPECS, course=TRACKS)
@settings(max_examples=40)
def test_speed_respects_every_limit(spec: CarSpec, course: track.Track) -> None:
    lap = lapsim.simulate_lap(spec, course)
    assert np.isfinite(lap.time) and lap.time > 0
    assert lap.top_speed <= lapsim.top_speed(spec, course.density) * (1 + 1e-9)
    for v, k in zip(lap.speed[::25], np.abs(course.curvature)[::25], strict=True):
        if k > 1e-6:
            assert v <= lapsim.corner_speed(spec, 1 / k, course.density) * (1 + 1e-9)


def test_lap_sim_repeats_exactly() -> None:
    t = track.generate(4)
    assert lapsim.simulate_lap(CarSpec(), t).time == lapsim.simulate_lap(CarSpec(), t).time


def test_race_gets_heavier_fuel_and_worn_tyres_right() -> None:
    course = track.generate(3, laps=30)
    fresh = lapsim.simulate_race(replace(CarSpec(), tyre_wear=0), course)
    assert fresh.lap_times[0] > fresh.lap_times[-1]  # lighter at the end
    worn = lapsim.simulate_race(replace(CarSpec(), fuel_burn=0, tyre_wear=0.01), course)
    assert worn.lap_times[-1] > worn.lap_times[0]
    assert worn.total == pytest.approx(worn.lap_times.sum())


def test_pit_stop_costs_time_but_resets_tyres() -> None:
    course = track.generate(3, laps=30)
    spec = replace(CarSpec(), tyre_wear=0.012)
    stopped = lapsim.simulate_race(spec, course, stops=1)
    assert stopped.total == pytest.approx(stopped.lap_times.sum() + lapsim.PIT_LOSS)
    assert stopped.lap_times[15] < stopped.lap_times[14]
    best = lapsim.best_strategy(spec, course)
    assert all(best.total <= lapsim.simulate_race(spec, course, stops=s).total for s in range(4))


@pytest.mark.parametrize(("laps", "stops"), [(0, 0), (5, 5), (5, -1)])
def test_silly_strategies_are_refused(laps: int, stops: int) -> None:
    with pytest.raises(ValueError):
        lapsim.simulate_race(CarSpec(), track.generate(1), laps=laps, stops=stops)


@given(a=st.floats(0, 60), b=st.floats(0, 60), wear=st.floats(0, 0.03))
def test_older_tyres_never_grip_better(a: float, b: float, wear: float) -> None:
    assume(a <= b)
    assert lapsim.tyre_grip(b, wear) <= lapsim.tyre_grip(a, wear) + 1e-12


# ---- tracks -----------------------------------------------------------------------------


@given(seed=st.integers(0, 100_000), twist=st.floats(0, 1))
@settings(max_examples=60)
def test_generated_tracks_are_usable(seed: int, twist: float) -> None:
    t = track.generate(seed, twist=twist)
    assert 3300 < t.length < 5300
    assert np.abs(t.curvature).max() <= 1 / track.MIN_RADIUS + 1e-12
    assert len(t.xy) == len(t.curvature)
    assert t.step == pytest.approx(track.STEP, rel=0.02)
    assert t.name and t.describe()


def test_same_seed_same_track() -> None:
    assert track.generate(12, twist=0.4) == track.generate(12, twist=0.4)
    assert track.generate(12).points != track.generate(13).points


def test_twist_makes_tracks_twistier() -> None:
    fast = np.mean([track.generate(s, twist=0).twistiness for s in range(12)])
    knot = np.mean([track.generate(s, twist=1).twistiness for s in range(12)])
    assert knot > fast + 0.1


def test_circle_curvature_and_length_by_hand() -> None:
    t = circle(200)
    assert np.allclose(np.abs(t.curvature), 1 / 200, rtol=0.01)
    assert t.length == pytest.approx(2 * math.pi * 200, rel=0.001)


def test_air_thins_with_height() -> None:
    assert track.air_density(0) == pytest.approx(1.225)
    assert track.air_density(3000) == pytest.approx(0.909, abs=0.003)
    assert track.air_density(-50) == track.air_density(0)


def test_hand_drawn_track() -> None:
    pts = np.array([[0, 0], [30, 0], [35, 15], [10, 20]], dtype=float)
    t = track.from_drawing("Mine", pts, length=3000)
    assert t.length == pytest.approx(3000, rel=0.03)
    with pytest.raises(ValueError, match="crosses"):
        track.from_drawing("Bow", np.array([[0, 0], [10, 10], [10, 0], [0, 10]], dtype=float))
    with pytest.raises(ValueError, match="4 points"):
        track.from_drawing("Few", pts[:3])


def test_track_files(tmp_path: Path) -> None:
    t = track.generate(9)
    file = tmp_path / "t.json"
    file.write_text(json.dumps(t.to_dict()))
    assert track.load_file(file) == t
    file.write_text('{"name": "x"}')
    with pytest.raises(ValueError, match="usable track"):
        track.load_file(file)


# ---- car ------------------------------------------------------------------------------------


@given(VECTORS)
def test_every_car_the_dials_allow_can_be_built(v: np.ndarray) -> None:
    from slipstream.shapes.geometry import is_simple

    design = CarDesign.from_vector(v)
    for part in design.parts():
        assert is_simple(part.outline), part.name
    assert np.allclose(design.vector(), v, atol=1e-4)
    assert CarDesign.from_dict(design.to_dict()) == design


@given(st.sampled_from([d.key for d in DIALS]), st.integers(-60, 60))
def test_dials_stop_at_their_limits(key: str, clicks: int) -> None:
    dial = next(d for d in DIALS if d.key == key)
    assert dial.low <= getattr(CarDesign().nudge(key, clicks), key) <= dial.high


def test_cooling() -> None:
    assert cooling_power(1.0) == 1.0
    assert cooling_power(0.0) < cooling_power(0.3) < 1
    assert cooling_power(0.4, 0.9) < cooling_power(0.4, 1.2)


def test_lopsided_cars_waste_downforce() -> None:
    assert usable_downforce(0.4, 0.55) == 0.4
    assert usable_downforce(0.4, 1.0) < 0.4
    assert usable_downforce(-0.1, 1.0) == -0.1


@pytest.mark.parametrize("bad", ["mass", "power", "grip", "drag_area"])
def test_impossible_cars_are_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        CarSpec(**{bad: 0})


# ---- budget -----------------------------------------------------------------------------------


@given(
    money=st.floats(0, 1e7), hours=st.floats(0, 200),
    actions=st.lists(st.tuples(st.booleans(), st.floats(0, 5e6), st.floats(0, 100)), max_size=30),
)  # fmt: skip
def test_budgets_never_go_negative(
    money: float, hours: float, actions: list[tuple[bool, float, float]]
) -> None:
    budget = Budget(money, hours)
    for spend, m, h in actions:
        before = (budget.money, budget.hours)
        if spend:
            try:
                budget.spend(m, h)
            except NotEnough:
                assert (budget.money, budget.hours) == before
        else:
            budget.earn(m, h)
        assert budget.money >= 0 and budget.hours >= 0


@pytest.mark.parametrize("bad", [-1.0, float("nan"), -0.01])
def test_negative_or_nonsense_costs_are_refused(bad: float) -> None:
    b = Budget()
    for call in (b.spend, b.earn):
        with pytest.raises(ValueError):
            call(money=bad)
        with pytest.raises(ValueError):
            call(hours=bad)
    with pytest.raises(ValueError):
        Budget(money=bad)


@pytest.mark.parametrize("upgrade", UPGRADES, ids=lambda u: u.key)
def test_upgrades_cost_more_each_time_and_run_out(upgrade: object) -> None:
    state = GameState(budget=Budget(1e9, 0))
    key = upgrade.key  # type: ignore[attr-defined]
    costs = []
    for _ in range(5):
        before = state.budget.money
        state.buy_upgrade(key)
        costs.append(before - state.budget.money)
    assert costs == sorted(costs) and costs[0] < costs[-1]
    with pytest.raises(NotEnough):
        state.buy_upgrade(key)
    course = track.generate(2)
    assert (
        lapsim.simulate_lap(apply_upgrades(CarSpec(), state.upgrades), course).time
        < lapsim.simulate_lap(CarSpec(), course).time
    )


# ---- campaign ------------------------------------------------------------------------------------


def test_there_are_twelve_different_challenges() -> None:
    assert len(campaign.CHALLENGES) == 12
    assert len({c.id for c in campaign.CHALLENGES}) == 12


@pytest.mark.parametrize("challenge", campaign.CHALLENGES, ids=lambda c: c.id)
def test_challenge_is_fair(challenge: campaign.Challenge) -> None:
    """The standard car must not ace it, and three stars must be possible."""
    start = campaign.attempt(challenge, challenge.rules.fix(CarDesign()), aero)
    assert start.legal or challenge.rules.drag_cap is not None
    assert start.stars < 3
    best, _ = campaign.find_best(challenge, aero)
    result = campaign.attempt(challenge, best, aero)
    assert result.legal and result.stars == 3, result.message
    a, b, c = challenge.stars
    assert (a > b > c) if challenge.lower_is_better else (a < b < c)
    assert len(challenge.brief) > 20 and len(challenge.lesson) > 20 and challenge.goal


def test_rules_are_enforced() -> None:
    twisty = campaign.BY_ID["twisty-business"]
    cheat = CarDesign(front_wing=20)
    out = campaign.attempt(twisty, cheat, aero)
    assert not out.legal and out.stars == 0 and "locked" in out.message
    assert twisty.rules.fix(cheat) == CarDesign()
    assert twisty.rules.is_open("rear_wing") and not twisty.rules.is_open("tail")
    pincher = campaign.BY_ID["penny-pincher"]
    far = CarDesign(front_wing=20, rear_wing=20)
    assert campaign.clicks_used(far) == 22
    assert "clicks" in campaign.attempt(pincher, far, aero).message


def test_best_result_is_kept() -> None:
    s = GameState()
    assert s.record("a", 1, 90.0, True)
    assert not s.record("a", 1, 91.0, True)
    assert s.record("a", 1, 89.0, True)
    assert s.record("a", 3, 80.0, True)
    assert not s.record("a", 0, 10.0, True)
    assert s.stars == 3


@pytest.mark.parametrize("offset", range(6))
def test_daily_challenge_depends_only_on_the_date(offset: int) -> None:
    day = date(2031, 3, 1 + offset)
    a, b = daily.challenge_for(day, aero), daily.challenge_for(day, aero)
    assert a == b
    assert a.stars[0] > a.stars[1] > a.stars[2] > 0


def test_different_days_differ() -> None:
    days = [daily.challenge_for(date(2031, 5, d), aero) for d in range(1, 6)]
    assert len({c.tracks for c in days}) == 5


# ---- season --------------------------------------------------------------------------------------------


def test_season_calendar() -> None:
    races = season.calendar(5)
    assert len(races) == season.ROUNDS == len({t.name for t in races})
    assert sum(t.altitude > 0 for t in races) == 2
    assert races == season.calendar(5)


def test_a_whole_season_adds_up() -> None:
    state = GameState(season=season.new_season(3))
    for k in range(season.ROUNDS):
        money = state.budget.money
        report = season.run_race(state, aero, aero)
        assert [f.place for f in report.finishes] == list(range(1, 8))
        assert report.finishes[0].gap == 0
        assert state.budget.money == money + report.prize
        assert state.season is not None and state.season["round"] == k + 1
    assert state.season is not None and season.finished(state.season)
    assert sum(p for _, p in season.standings(state.season)) == season.ROUNDS * sum(season.POINTS)
    json.dumps(state.to_doc())
    with pytest.raises(ValueError, match="finished"):
        season.run_race(state, aero, aero)


def test_rivals_have_their_own_taste() -> None:
    ideal = {s.team: season.rival_design(s, 1.0) for s in season.RIVALS}
    assert len(set(ideal.values())) == len(season.RIVALS)
    drag = {team: aero(d)[0] for team, d in ideal.items()}
    assert drag["Tin Comet Garage"] < drag["Nettlebray"]


def test_slower_teams_get_more_tunnel_time() -> None:
    assert list(season.HOURS_BACK) == sorted(season.HOURS_BACK)
    assert list(season.PRIZES) == sorted(season.PRIZES, reverse=True)


# ---- chase ---------------------------------------------------------------------------------------------


@given(a=st.floats(0, 300), b=st.floats(0, 300))
def test_tow_and_dirty_air_fade_with_distance(a: float, b: float) -> None:
    assume(a < b)
    assert chase.tow(a) <= chase.tow(b) <= 1
    assert chase.dirty_air(a) <= chase.dirty_air(b) <= 1


def test_no_tow_when_in_front() -> None:
    assert chase.tow(-3) == 1 and chase.dirty_air(-3) == 1


def run_chase(tucked: bool, seconds: float = 40) -> chase.Chase:
    c = chase.Chase(circle(3000), CarSpec(), CarSpec(), gap=30, tucked=tucked)
    for _ in range(int(seconds / 0.05)):
        c.tick()
    return c


def test_the_tow_lets_you_catch_up_on_a_straight() -> None:
    assert run_chase(True).current_gap < run_chase(False).current_gap - 5


def test_you_cannot_drive_through_the_leader() -> None:
    c = run_chase(True, 80)
    assert c.current_gap > 0


def test_battery_drains_and_refills() -> None:
    c = chase.Chase(circle(3000), CarSpec(), CarSpec())
    c.boosting = True
    for _ in range(100):
        c.tick()
    low = c.battery
    c.boosting = False
    for _ in range(100):
        c.tick()
    assert low < 0.6 and c.battery > low


def test_a_quicker_car_can_win_the_chase() -> None:
    c = chase.Chase(circle(1500), replace(CarSpec(), power=700_000), CarSpec(), laps=1, gap=15)
    while not c.finished and c.time < 600:
        c.tucked = c.current_gap > 12
        c.tick()
    assert c.won and "win" in c.message


def test_tandem_parts_do_not_touch() -> None:
    parts, setup = chase.tandem(CarDesign(), 0.6)
    assert len(parts) == 6 and setup.nx == 480
    assert max(p.outline[:, 0].max() for p in parts[:3]) < min(
        p.outline[:, 0].min() for p in parts[3:]
    )


def test_spec_from_aero_adds_wheel_drag() -> None:
    a = spec_from_aero(CarDesign(), 0.3, 0.2)
    b = spec_from_aero(CarDesign(), 0.2, 0.2)
    assert a.drag_area - b.drag_area == pytest.approx(0.32)
    assert b.drag_area > 0.30 + 0.64  # wheels, then body, then a bit of induced drag


def test_downforce_has_diminishing_returns_and_costs_drag() -> None:
    areas = [full_size_areas(0.3, d) for d in (0.0, 0.4, 0.8, 1.2)]
    gains = np.diff([a[1] for a in areas])
    assert (gains > 0).all() and (np.diff(gains) < 0).all()
    assert (np.diff([a[0] for a in areas]) > 0).all()
