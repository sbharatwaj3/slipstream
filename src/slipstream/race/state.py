"""Your team: money, tunnel hours, car, upgrades and progress. This is what gets saved."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from slipstream.race.car import CarDesign, CarSpec, spec_from_aero
from slipstream.store.migrations import CURRENT, SaveError, migrate

START_MONEY = 1_000_000.0
START_HOURS = 60.0
RUN_MONEY = 15_000.0
RUN_HOURS = 4.0


class NotEnough(ValueError):
    """You cannot afford that."""


@dataclass
class Budget:
    """Money and wind tunnel hours. Neither can ever go below zero."""

    money: float = START_MONEY
    hours: float = START_HOURS

    def __post_init__(self) -> None:
        if not (self.money >= 0 and self.hours >= 0):
            raise ValueError("a budget cannot start below zero")

    def can_afford(self, money: float = 0, hours: float = 0) -> bool:
        return money <= self.money and hours <= self.hours

    def spend(self, money: float = 0, hours: float = 0) -> None:
        """Pay for something, all or nothing."""
        if not (money >= 0 and hours >= 0):
            raise ValueError("costs cannot be negative")
        if money > self.money:
            raise NotEnough(f"That costs {money:,.0f} credits but you have {self.money:,.0f}.")
        if hours > self.hours:
            raise NotEnough(f"That needs {hours:g} tunnel hours but you have {self.hours:g}.")
        self.money -= money
        self.hours -= hours

    def earn(self, money: float = 0, hours: float = 0) -> None:
        if not (money >= 0 and hours >= 0):
            raise ValueError("income cannot be negative")
        self.money += money
        self.hours += hours


@dataclass(frozen=True)
class Upgrade:
    key: str
    label: str
    help: str
    base_cost: float
    limit: int

    def cost(self, level: int) -> float:
        """Each step costs more than the last."""
        return self.base_cost * (1 + 0.6 * level)


UPGRADES: tuple[Upgrade, ...] = (
    Upgrade("light", "Lighter parts", "Saves 8 kg: quicker everywhere.", 90_000, 5),
    Upgrade("engine", "Engine work", "2% more power: quicker on straights.", 120_000, 5),
    Upgrade("tyres", "Tyre know-how", "1% more grip and slower wear.", 110_000, 5),
)
UPGRADE = {u.key: u for u in UPGRADES}


def apply_upgrades(spec: CarSpec, upgrades: dict[str, int]) -> CarSpec:
    return replace(
        spec,
        mass=spec.mass - 8 * upgrades.get("light", 0),
        power=spec.power * (1 + 0.02 * upgrades.get("engine", 0)),
        grip=spec.grip * (1 + 0.01 * upgrades.get("tyres", 0)),
        tyre_wear=spec.tyre_wear * 0.94 ** upgrades.get("tyres", 0),
    )


@dataclass
class GameState:
    """Everything about one save slot."""

    team: str = "Paper Kite Works"
    budget: Budget = field(default_factory=Budget)
    design: CarDesign = field(default_factory=CarDesign)
    upgrades: dict[str, int] = field(default_factory=dict)
    campaign: dict[str, dict[str, Any]] = field(default_factory=dict)
    season: dict[str, Any] | None = None
    tutorial_step: int = 0

    @property
    def stars(self) -> int:
        return sum(int(c["stars"]) for c in self.campaign.values())

    def record(self, challenge: str, stars: int, value: float, lower_is_better: bool) -> bool:
        """Keep the best attempt at a challenge. True if it is a new best."""
        old = self.campaign.get(challenge)
        if old is not None and old["best"] is not None:
            better = value < old["best"] if lower_is_better else value > old["best"]
            if not (stars > old["stars"] or (stars == old["stars"] and better)):
                return False
        if old is not None and stars < old["stars"]:
            return False
        self.campaign[challenge] = {"stars": stars, "best": value}
        return True

    def buy_upgrade(self, key: str) -> None:
        upgrade, level = UPGRADE[key], self.upgrades.get(key, 0)
        if level >= upgrade.limit:
            raise NotEnough(f"{upgrade.label} is already as good as it gets.")
        self.budget.spend(upgrade.cost(level))
        self.upgrades[key] = level + 1

    def spec(
        self, drag: float, downforce: float, balance: float = 0.55, density: float = 1.225
    ) -> CarSpec:
        """The full car: tunnel numbers plus upgrades."""
        base = spec_from_aero(self.design, drag, downforce, balance, air_density=density)
        return apply_upgrades(base, self.upgrades)

    def to_doc(self) -> dict[str, Any]:
        return {
            "version": CURRENT,
            "team": {"name": self.team, "upgrades": dict(self.upgrades)},
            "money": self.budget.money,
            "hours": self.budget.hours,
            "design": self.design.to_dict(),
            "campaign": {k: dict(v) for k, v in self.campaign.items()},
            "season": self.season,
            "tutorial_step": self.tutorial_step,
        }

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> GameState:
        """Load any save version."""
        doc = migrate(doc)
        try:
            return cls(
                team=str(doc["team"]["name"]),
                budget=Budget(float(doc["money"]), float(doc["hours"])),
                design=CarDesign.from_dict(doc["design"]),
                upgrades={
                    str(k): min(int(v), UPGRADE[k].limit)
                    for k, v in doc["team"].get("upgrades", {}).items()
                    if k in UPGRADE
                },
                campaign={
                    str(k): {"stars": int(v["stars"]), "best": v["best"]}
                    for k, v in doc["campaign"].items()
                },
                season=doc["season"],
                tutorial_step=int(doc["tutorial_step"]),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise SaveError(f"this save is damaged: {exc!r}") from None
