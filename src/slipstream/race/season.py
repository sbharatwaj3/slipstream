"""Season mode: eight races against six rival teams, each with its own taste in cars."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from slipstream.optimize.cmaes import CMAES
from slipstream.race.car import DIALS, CarDesign, CarSpec, spec_from_aero
from slipstream.race.lapsim import best_strategy, simulate_race
from slipstream.race.state import GameState
from slipstream.race.track import Track, generate

AeroFn = Callable[[CarDesign], tuple[float, float, float]]
POINTS = (12, 9, 7, 5, 4, 3, 2)
PRIZES = (420_000, 360_000, 310_000, 270_000, 240_000, 220_000, 200_000)
# Slower teams get more tunnel time, which keeps the season close.
HOURS_BACK = (12, 14, 16, 18, 20, 22, 24)
ROUNDS = 8


@dataclass(frozen=True)
class Style:
    """What a rival team believes in. The weights say how much they like each thing."""

    team: str
    driver: str
    motto: str
    downforce: float
    drag: float
    skill: float
    growth: float


RIVALS: tuple[Style, ...] = (
    Style("Tin Comet Garage", "Ilse Quarrow", "Straight-line speed above all", 0.35, 1.0, 0.0,
          0.09),
    Style("Nettlebray", "Bram Okonquist", "Big wings, big grip", 1.0, 0.25, -0.0005, 0.08),
    Style("Quillfire Works", "Tavi Renshollow", "A bit of everything, done well", 0.8, 0.8,
          -0.001, 0.11),
    Style("Moss & Thimble", "Juno Pellwether", "Slow start, strong finish", 0.75, 0.6, 0.0015,
          0.16),
    Style("Low Ember Racing", "Odo Larkmarsh", "Everything comes from the floor", 0.9, 0.7,
          0.001, 0.09),
    Style("Paper Heron", "Suri Vantongeren", "Bold ideas on a small budget", 0.6, 0.5, 0.002,
          0.13),
)  # fmt: skip


@lru_cache(maxsize=32)
def _target(style: Style) -> CarDesign:
    """The car this team would build with endless time, given its taste."""
    from slipstream.aero.surrogate import default_surrogate

    model = default_surrogate()
    search = CMAES(np.full(len(DIALS), 0.5), 0.2, population=16, seed=len(style.team))
    for _ in range(35):
        guesses = search.ask()
        inside = np.clip(guesses, 0, 1)
        y = model.mean(inside)
        lopsided = np.abs(y[:, 2] - 0.55)
        hot = np.maximum(0, 0.5 - inside[:, -1])  # nobody wants a cooked engine
        score = style.drag * y[:, 0] * 1.5 - style.downforce * y[:, 1] + 0.1 * lopsided
        search.tell(guesses, score + 0.2 * hot + np.abs(guesses - inside).sum(axis=1))
    return CarDesign.from_vector(np.clip(search.mean, 0, 1))


def rival_design(style: Style, progress: float) -> CarDesign:
    """Rivals begin near a basic car and drift toward their ideal as the season goes on."""
    a, b = CarDesign(rear_wing=6, front_wing=5, diffuser=4).vector(), _target(style).vector()
    return CarDesign.from_vector(a + (b - a) * float(np.clip(progress, 0, 1)))


def calendar(seed: int) -> list[Track]:
    """Eight original tracks with a spread of characters."""
    rng = np.random.default_rng([seed, 77])
    twists = rng.permutation(np.linspace(0.0, 1.0, ROUNDS))
    high = set(rng.choice(ROUNDS, 2, replace=False).tolist())
    names: set[str] = set()
    out: list[Track] = []
    for k in range(ROUNDS):
        number = seed * 100 + k
        track = generate(
            number,
            twist=float(twists[k]),
            altitude=float(rng.integers(12, 28) * 100) if k in high else 0.0,
            length=float(rng.uniform(3400, 5200)),
            laps=int(rng.integers(18, 31)),
        )
        if track.name in names:
            track = replace(track, name=f"New {track.name}")
        names.add(track.name)
        out.append(track)
    return out


def new_season(seed: int) -> dict[str, Any]:
    """Fresh season data, ready to go in a save file."""
    return {
        "seed": seed,
        "round": 0,
        "points": {"you": 0, **{s.team: 0 for s in RIVALS}},
        "results": [],
    }


@dataclass(frozen=True)
class Finish:
    """One team's result in a race."""

    place: int
    team: str
    driver: str
    time: float
    gap: float
    stops: int
    points: int
    you: bool = False


@dataclass(frozen=True)
class RaceReport:
    track: str
    finishes: tuple[Finish, ...]
    prize: float
    hours: float

    @property
    def your_place(self) -> int:
        return next(f.place for f in self.finishes if f.you)


def rival_spec(style: Style, round_number: int, aero: AeroFn, density: float) -> CarSpec:
    design = rival_design(style, 0.25 + style.growth * round_number)
    drag, downforce, balance = aero(design)
    spec = spec_from_aero(design, drag, downforce, balance, air_density=density)
    return replace(spec, power=spec.power * (1 + 0.004 * round_number))


def run_race(
    state: GameState, aero_you: AeroFn, aero_rivals: AeroFn, stops: int | None = None
) -> RaceReport:
    """Race the next round, hand out points, prize money and tunnel hours."""
    season = state.season
    if season is None:
        raise ValueError("start a season first")
    number = int(season["round"])
    if number >= ROUNDS:
        raise ValueError("this season is finished")
    track = calendar(int(season["seed"]))[number]
    rng = np.random.default_rng([int(season["seed"]), number, 5])
    spec = state.spec(*aero_you(state.design), density=track.density)
    mine = best_strategy(spec, track) if stops is None else simulate_race(spec, track, stops=stops)
    luck = rng.normal(0, 0.0012, len(RIVALS) + 1)
    entries = [("you", "You", mine.total * (1 + luck[0]), mine.stops)]
    for k, style in enumerate(RIVALS, 1):
        race = best_strategy(rival_spec(style, number, aero_rivals, track.density), track)
        total = race.total * (1 + style.skill + luck[k])
        entries.append((style.team, style.driver, total, race.stops))
    entries.sort(key=lambda e: e[2])
    first = entries[0][2]
    finishes = tuple(
        Finish(p + 1, team, driver, t, t - first, s, POINTS[p], team == "you")
        for p, (team, driver, t, s) in enumerate(entries)
    )
    for f in finishes:
        season["points"][f.team] += f.points
    place = next(f.place for f in finishes if f.you)
    prize, hours = float(PRIZES[place - 1]), float(HOURS_BACK[place - 1])
    state.budget.earn(prize, hours)
    season["results"].append({
        "track": track.name, "place": place, "finishes": [asdict(f) for f in finishes],
    })  # fmt: skip
    season["round"] = number + 1
    return RaceReport(track.name, finishes, prize, hours)


def standings(season: dict[str, Any]) -> list[tuple[str, int]]:
    """Teams from most points to fewest."""
    return sorted(((str(k), int(v)) for k, v in season["points"].items()), key=lambda kv: -kv[1])


def finished(season: dict[str, Any]) -> bool:
    return int(season["round"]) >= ROUNDS
