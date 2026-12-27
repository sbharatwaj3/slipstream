"""Twelve challenges, each teaching one idea about race car aero."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from typing import Literal

import numpy as np

from slipstream.optimize.cmaes import CMAES
from slipstream.race.car import DIALS, CarDesign, CarSpec, spec_from_aero
from slipstream.race.lapsim import best_strategy, simulate_lap
from slipstream.race.track import Track, generate

Metric = Literal["drag_area", "downforce_area", "lap", "race", "tour"]
# Maps a design to (drag, downforce, balance) coefficients.
AeroFn = Callable[[CarDesign], tuple[float, float, float]]

UNITS = {
    "drag_area": ("drag area", "m2", 3),
    "downforce_area": ("downforce area", "m2", 2),
    "lap": ("lap time", "s", 2),
    "race": ("race time", "s", 1),
    "tour": ("three laps added up", "s", 2),
}


@dataclass(frozen=True)
class TrackPlan:
    """A recipe for a seeded track."""

    seed: int
    twist: float
    altitude: float = 0.0
    laps: int = 20
    name: str | None = None

    def build(self) -> Track:
        return _build(self)


@lru_cache(maxsize=64)
def _build(plan: TrackPlan) -> Track:
    return generate(plan.seed, twist=plan.twist, altitude=plan.altitude, laps=plan.laps,
                    name=plan.name)  # fmt: skip


@dataclass(frozen=True)
class Rules:
    """What this challenge changes or forbids."""

    power: float = 1.0
    heat: float = 0.0
    wear: float = 1.0
    locked: dict[str, float] = field(default_factory=dict)
    free: tuple[str, ...] | None = None
    drag_cap: float | None = None
    max_clicks: int | None = None

    def fix(self, design: CarDesign) -> CarDesign:
        """Force locked dials back to what the rules say."""
        base = CarDesign()
        if self.free is not None:
            keep = {k: getattr(design, k) for k in self.free}
            design = replace(base, **keep)
        return replace(design, **self.locked).clamped()

    def is_open(self, key: str) -> bool:
        return key not in self.locked and (self.free is None or key in self.free)


@dataclass(frozen=True)
class Challenge:
    """``stars`` holds the limits for one, two and three stars."""

    id: str
    title: str
    brief: str
    lesson: str
    metric: Metric
    stars: tuple[float, float, float]
    tracks: tuple[TrackPlan, ...] = ()
    rules: Rules = field(default_factory=Rules)

    @property
    def lower_is_better(self) -> bool:
        return self.metric != "downforce_area"

    @cached_property
    def goal(self) -> str:
        name, unit, digits = UNITS[self.metric]
        verb = "under" if self.lower_is_better else "over"
        limits = " / ".join(f"{v:.{digits}f}" for v in self.stars)
        return f"Get your {name} {verb} {limits} {unit} for 1 / 2 / 3 stars."

    def star_count(self, value: float) -> int:
        if self.lower_is_better:
            return sum(value <= limit for limit in self.stars)
        return sum(value >= limit for limit in self.stars)


@dataclass(frozen=True)
class Outcome:
    """Result of one attempt."""

    value: float
    stars: int
    legal: bool
    message: str
    spec: CarSpec

    @property
    def score_text(self) -> str:
        return f"{self.value:.3f}"


def clicks_used(design: CarDesign) -> int:
    """How many dial clicks away from the standard car."""
    base = CarDesign()
    return int(sum(round(abs(getattr(design, d.key) - getattr(base, d.key)) / d.step)
                   for d in DIALS))  # fmt: skip


def car_spec(design: CarDesign, aero: AeroFn, rules: Rules, density: float) -> CarSpec:
    drag, downforce, balance = aero(design)
    spec = spec_from_aero(design, drag, downforce, balance, air_density=density / (1 + rules.heat))
    return replace(spec, power=spec.power * rules.power, tyre_wear=spec.tyre_wear * rules.wear)


def measure(challenge: Challenge, design: CarDesign, aero: AeroFn) -> tuple[float, CarSpec]:
    """The raw score, with no star or rule checks."""
    rules = challenge.rules
    tracks = [plan.build() for plan in challenge.tracks]
    spec = car_spec(design, aero, rules, tracks[0].density if tracks else 1.225)
    if challenge.metric == "drag_area":
        return spec.drag_area, spec
    if challenge.metric == "downforce_area":
        return spec.downforce_area, spec
    if challenge.metric == "race":
        return best_strategy(spec, tracks[0]).total, spec
    total = sum(simulate_lap(car_spec(design, aero, rules, t.density), t).time for t in tracks)
    return total, spec


def violations(challenge: Challenge, design: CarDesign, spec: CarSpec) -> list[str]:
    """Which rules this car breaks, in plain words."""
    rules, out = challenge.rules, []
    if rules.fix(design) != design:
        out.append("a locked dial was moved")
    if rules.max_clicks is not None and clicks_used(design) > rules.max_clicks:
        out.append(f"{clicks_used(design)} dial clicks used, only {rules.max_clicks} allowed")
    if rules.drag_cap is not None and spec.drag_area > rules.drag_cap:
        out.append(f"drag area {spec.drag_area:.3f} is over the {rules.drag_cap:.3f} limit")
    return out


def attempt(challenge: Challenge, design: CarDesign, aero: AeroFn) -> Outcome:
    """Try the challenge with this car."""
    value, spec = measure(challenge, design, aero)
    broken = violations(challenge, design, spec)
    if broken:
        return Outcome(value, 0, False, "Not allowed: " + "; ".join(broken) + ".", spec)
    stars = challenge.star_count(value)
    name, unit, digits = UNITS[challenge.metric]
    message = f"Your {name}: {value:.{digits}f} {unit}. "
    if stars == 3:
        message += "Three stars! " + challenge.lesson
    else:
        gap = abs(value - challenge.stars[stars])
        word = "less" if challenge.lower_is_better else "more"
        message += f"You need {gap:.{digits}f} {unit} {word} for {stars + 1} star(s)."
    return Outcome(value, stars, True, message, spec)


def find_best(
    challenge: Challenge, aero: AeroFn, *, rounds: int = 40, seed: int = 3
) -> tuple[CarDesign, float]:
    """Let the computer solve a challenge. Used to set fair star limits and daily goals."""
    rules, sign = challenge.rules, 1.0 if challenge.lower_is_better else -1.0
    best, best_value = rules.fix(CarDesign()), np.inf

    def cost(v: np.ndarray) -> tuple[float, CarDesign]:
        design = _snap(rules.fix(CarDesign.from_vector(np.clip(v, 0, 1))))
        value, spec = measure(challenge, design, aero)
        penalty = 0.0
        if rules.drag_cap is not None:
            penalty += 50 * max(0.0, spec.drag_area - rules.drag_cap)
        if rules.max_clicks is not None:
            penalty += 0.5 * max(0, clicks_used(design) - rules.max_clicks)
        outside = float(np.abs(v - np.clip(v, 0, 1)).sum())
        return sign * value + penalty + 0.05 * outside, design

    for restart in range(2):
        search = CMAES(CarDesign().vector() if restart == 0 else np.full(len(DIALS), 0.5),
                       0.25, population=12, seed=seed + restart)  # fmt: skip
        for _ in range(rounds):
            guesses = search.ask()
            scored = [cost(g) for g in guesses]
            scores = np.array([s for s, _ in scored])
            k = int(np.argmin(scores))
            if scores[k] < best_value:
                _value, spec = measure(challenge, scored[k][1], aero)
                if not violations(challenge, scored[k][1], spec):
                    best_value, best = float(scores[k]), scored[k][1]
            search.tell(guesses, scores)
    return best, measure(challenge, best, aero)[0]


def _snap(design: CarDesign) -> CarDesign:
    """Round to whole dial clicks, so every answer is one the player can dial in."""
    base = CarDesign()
    values = {
        d.key: getattr(base, d.key)
        + round((getattr(design, d.key) - getattr(base, d.key)) / d.step) * d.step
        for d in DIALS
    }
    return CarDesign(**values).clamped()


CHALLENGES: tuple[Challenge, ...] = (
    Challenge(
        "first-breath", "First Breath",
        "Make the slipperiest car you can. Nothing else matters today.",
        "Flat wings, a low body and a slim tail leave the smallest hole in the air.",
        "drag_area", (1.19, 0.992, 0.85),
    ),
    Challenge(
        "stick-to-it", "Stick to It",
        "Push the car into the road as hard as you can, but keep the drag area under 1.35.",
        "Free downforce comes from the floor. Wings always send a bill in drag.",
        "downforce_area", (1.91, 2.16, 2.35), rules=Rules(drag_cap=1.35),
    ),
    Challenge(
        "twisty-business", "Twisty Business",
        "Find the fastest rear wing angle for a twisty track with small engines (45 % power). "
        "Only that dial moves.",
        "Too flat and you slide; too steep and the engine cannot drag it along. The best is between.",
        "lap", (109.41, 109.2, 109.06), (TrackPlan(11, 0.7, name="Knotweed Lanes"),),
        Rules(power=0.45, free=("rear_wing",)),
    ),
    Challenge(
        "long-legs", "Long Legs",
        "Long straights, few corners. Build a car that can really stretch its legs.",
        "When you are flat out most of the lap, every bit of drag costs time.",
        "lap", (78.89, 77.67, 76.78), (TrackPlan(5, 0.0, name="Marrow Mile"),),
    ),
    Challenge(
        "lean-power", "Lean Power",
        "New rule: engines cut to 55 % power. Survive on a mixed track.",
        "With little power you cannot push through drag, so trim the wings.",
        "lap", (83.31, 81.45, 80.12), (TrackPlan(21, 0.45, name="Fennel Ring"),), Rules(power=0.55),
    ),
    Challenge(
        "thin-air", "Thin Air",
        "This track is 2,900 m up a mountain. Thin air makes less drag, less grip, less cooling.",
        "In thin air wings feel smaller, so you run them steeper than usual.",
        "lap", (94.45, 91.88, 90.04), (TrackPlan(33, 0.6, altitude=2900, name="Cloudberry Pass"),),
    ),
    Challenge(
        "hot-day", "Hot Day",
        "A heat wave. If the engine cannot breathe it loses power.",
        "Cooling costs drag, but a cooked engine costs more.",
        "lap", (82.26, 80.02, 78.41), (TrackPlan(42, 0.35, name="Saltbox Sands"),), Rules(heat=0.45),
    ),
    Challenge(
        "no-wings", "No Wings Allowed",
        "Both wings are bolted flat. Find grip somewhere else.",
        "The floor and diffuser turn the gap under the car into a suction pump.",
        "lap", (105.29, 102.14, 99.88), (TrackPlan(8, 0.8, name="Thistle Hollow"),),
        Rules(locked={"front_wing": 0.0, "rear_wing": 0.0}),
    ),
    Challenge(
        "low-rider", "Low Rider",
        "Only ride height and diffuser move. Find the sweet spot under the floor.",
        "Too high wastes the ground effect; too low chokes the air.",
        "downforce_area", (1.76, 1.93, 2.04), rules=Rules(free=("ride_height", "diffuser")),
    ),
    Challenge(
        "long-haul", "Long Haul",
        "A 45 lap race on tyres that wear out fast. Your crew picks the best stops.",
        "Grip from air never wears out, so downforce looks after your race.",
        "race", (3945.0, 3837.0, 3760.0), (TrackPlan(17, 0.55, laps=45, name="Harrow Downs"),),
        Rules(wear=2.5),
    ),
    Challenge(
        "penny-pincher", "Penny Pincher",
        "The workshop will only turn the dials 8 clicks in total. Spend them well.",
        "Change the thing that matters most first.",
        "lap", (81.16, 78.9, 77.28), (TrackPlan(29, 0.5, name="Copper Weir"),), Rules(max_clicks=8),
    ),
    Challenge(
        "grand-tour", "Grand Tour",
        "One car, three very different tracks. Lowest total time wins.",
        "The best all-rounder is rarely the best at any one thing.",
        "tour", (305.47, 299.24, 294.76),
        (TrackPlan(51, 0.95, name="Bramble Knot"), TrackPlan(52, 0.05, name="Osprey Reach"),
         TrackPlan(53, 0.5, altitude=2000, name="Lantern Ridge")),
    ),
)  # fmt: skip
BY_ID = {c.id: c for c in CHALLENGES}
