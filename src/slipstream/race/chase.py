"""Slipstream racing: hide behind the car in front, then pull out and pass.

Close behind another car the air is already moving with it. That gives you a tow
(less drag, so more speed on straights) and dirty air (less downforce, so less grip
in corners). The trick is choosing when to use which.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.race.car import CarDesign, CarSpec
from slipstream.race.lapsim import simulate_lap
from slipstream.race.track import Track
from slipstream.shapes.scene import Setup
from slipstream.shapes.shape import Part

Array = NDArray[Any]
CAR_LENGTH = 5.0
MAX_TOW = 0.38
MAX_DIRTY = 0.32


def tow(gap: float) -> float:
    """Drag multiplier when following ``gap`` metres behind: 1 is clean air."""
    if gap < 0:
        return 1.0
    return 1 - MAX_TOW * float(np.exp(-gap / 28))


def dirty_air(gap: float) -> float:
    """Downforce multiplier when following ``gap`` metres behind."""
    if gap < 0:
        return 1.0
    return 1 - MAX_DIRTY * float(np.exp(-gap / 16))


def tandem(design: CarDesign, gap_lengths: float) -> tuple[list[Part], Setup]:
    """Two cars nose to tail, to see the tow in the tunnel. The follower is parts 4 to 6."""
    parts = design.parts()
    offset = np.array([1 + gap_lengths, 0.0])
    both = parts + [Part(f"follower {p.name}", p.outline + offset) for p in parts]
    return both, design.setup(size=0.24, nose=0.12, nx=480, ny=150)


@dataclass
class Chase:
    """A pursuit you can play one tick at a time."""

    track: Track
    you: CarSpec
    leader: CarSpec
    laps: int = 2
    gap: float = 25.0
    tucked: bool = True
    battery: float = 1.0
    boosting: bool = False
    time: float = 0.0
    message: str = "Tuck in behind to catch the tow."

    def __post_init__(self) -> None:
        self._leader_lap = simulate_lap(self.leader, self.track)
        self.your_distance = 0.0
        self.speed = float(self._leader_lap.speed[0])
        self.leader_distance = self.gap
        # The brake envelope: the most speed you can carry at each point and still
        # make the next corner. Computed for clean air and for the dirtiest air.
        strong = replace(self.you, power=self.you.power * 50, drag_area=1e-3)
        self._clean = simulate_lap(strong, self.track).speed
        murky = replace(strong, downforce_area=self.you.downforce_area * (1 - MAX_DIRTY))
        self._dirty = simulate_lap(murky, self.track).speed

    def _at(self, table: Array, distance: float) -> float:
        return float(table[int(distance / self.track.step) % len(table)])

    @property
    def current_gap(self) -> float:
        """Metres to the leader; negative when you are ahead."""
        return self.leader_distance - self.your_distance

    @property
    def tow_now(self) -> float:
        return tow(self.current_gap) if self.tucked else 1.0

    @property
    def dirty_now(self) -> float:
        return dirty_air(self.current_gap) if self.tucked else 1.0

    @property
    def finished(self) -> bool:
        return max(self.leader_distance, self.your_distance) >= self.laps * self.track.length

    @property
    def won(self) -> bool:
        return self.finished and self.your_distance > self.leader_distance

    def tick(self, dt: float = 0.05) -> None:
        """Advance the chase a moment."""
        if self.finished:
            return
        self.time += dt
        self.leader_distance += self._at(self._leader_lap.speed, self.leader_distance) * dt
        gap, rho = self.current_gap, self.track.density
        clean, dirty = (self._at(t, self.your_distance) for t in (self._clean, self._dirty))
        murk = (1 - self.dirty_now) / MAX_DIRTY
        limit = clean + (dirty - clean) * murk
        power = self.you.power
        if self.boosting and self.battery > 0:
            power *= 1.18
            self.battery = max(0.0, self.battery - dt / 9)
        elif not self.boosting:
            self.battery = min(1.0, self.battery + dt / 60)
        v = max(self.speed, 5.0)
        drag = 0.5 * rho * self.you.drag_area * self.tow_now * v * v
        push = min(power / v, 0.62 * self.you.grip * self.you.mass * 9.81)
        self.speed = min(v + (push - drag) / self.you.mass * dt, limit)
        advance = self.speed * dt
        if self.tucked and gap >= 0 and gap - advance < CAR_LENGTH * 0.3:
            # Tucked right up behind: you cannot drive through the other car.
            room = max(0.0, gap - CAR_LENGTH * 0.3)
            leader_step = self._at(self._leader_lap.speed, self.leader_distance) * dt
            if advance > room + leader_step:
                advance = room + leader_step
                self.speed = advance / dt
        self.your_distance += advance
        self._comment()

    def _comment(self) -> None:
        gap = self.current_gap
        if self.finished:
            self.message = (
                "You got past and stayed there. You win!"
                if self.won
                else ("The leader held on. Try pulling out earlier on a long straight.")
            )
        elif gap < 0:
            self.message = "You are in front. Now they get the tow, so make it stick!"
        elif (
            self.tucked and self.dirty_now < 0.9 and self._at(self._clean, self.your_distance) < 60
        ):
            self.message = "Dirty air: less grip in this corner. Move aside for clean air."
        elif self.tucked and self.tow_now < 0.85:
            self.message = "Big tow! Less drag, so you are catching up. Pull out to pass."
        elif self.tucked:
            self.message = "Too far back for much tow. Use the battery to close in."
        else:
            self.message = "Clean air: full grip and full drag."
