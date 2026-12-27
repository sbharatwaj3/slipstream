"""Your race car: seven dials that set its shape, plus its weight, engine and tyres.

The tunnel sees a thin slice down the middle of the car, where the floor does its
work. The wheels sit either side of that slice, so they are drawn as ghosts and
their drag is added as a fixed amount.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes import geometry
from slipstream.shapes.naca import naca4
from slipstream.shapes.scene import Setup
from slipstream.shapes.shape import Part, Wheel

Array = NDArray[Any]


@dataclass(frozen=True)
class Dial:
    """One thing you can adjust, with its limits and a plain explanation."""

    key: str
    label: str
    low: float
    high: float
    step: float
    unit: str
    help: str


DIALS: tuple[Dial, ...] = (
    Dial("front_wing", "Front wing angle", 0, 20, 1, "deg",
         "Steeper pushes the nose down harder but makes more drag."),
    Dial("rear_wing", "Rear wing angle", 0, 24, 1, "deg",
         "Steeper pushes the tail down harder. Past a point the air lets go (stall)."),
    Dial("ride_height", "Ride height", 0.03, 0.09, 0.005, "x length",
         "Gap under the floor. Low speeds the air up and sucks the car down."),
    Dial("diffuser", "Diffuser ramp", 0, 16, 1, "deg",
         "The upswept floor at the back. It pulls air out from under the car."),
    Dial("body_height", "Body height", 0.14, 0.24, 0.01, "x length",
         "A taller body punches a bigger hole in the air."),
    Dial("tail", "Tail taper", 0, 1, 0.1, "",
         "0 is a chopped-off tail with a big wake, 1 is long and slim."),
    Dial("cooling", "Cooling opening", 0, 1, 0.1, "",
         "Bigger keeps the engine cool and strong, but adds drag."),
)  # fmt: skip
DIAL = {d.key: d for d in DIALS}


@dataclass(frozen=True)
class CarDesign:
    """The seven dials."""

    front_wing: float = 8.0
    rear_wing: float = 10.0
    ride_height: float = 0.055
    diffuser: float = 8.0
    body_height: float = 0.18
    tail: float = 0.5
    cooling: float = 0.5

    def clamped(self) -> CarDesign:
        """The nearest design inside every dial's limits."""
        values = {
            d.key: round(float(np.clip(getattr(self, d.key), d.low, d.high)), 6) for d in DIALS
        }
        return CarDesign(**values)

    def nudge(self, key: str, clicks: float) -> CarDesign:
        dial = DIAL[key]
        return replace(self, **{key: getattr(self, key) + clicks * dial.step}).clamped()

    def vector(self) -> Array:
        """All dials scaled to 0..1."""
        return np.array([(getattr(self, d.key) - d.low) / (d.high - d.low) for d in DIALS])

    @classmethod
    def from_vector(cls, v: Array) -> CarDesign:
        values = {
            d.key: float(d.low + np.clip(x, 0, 1) * (d.high - d.low))
            for d, x in zip(DIALS, v, strict=True)
        }
        return cls(**values).clamped()

    def to_dict(self) -> dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CarDesign:
        known = {d.key for d in DIALS}
        return cls(**{k: float(v) for k, v in data.items() if k in known}).clamped()

    # ---- geometry -------------------------------------------------------------

    def body(self) -> Array:
        """Side outline of the bodywork; the floor is at y = 0."""
        h = self.body_height
        tail_top = 0.05 + (1 - self.tail) * (h - 0.06)
        kick = np.tan(np.radians(self.diffuser)) * 0.24
        lip = 0.05 * self.cooling
        roof = [
            (0.93, max(tail_top, kick + 0.035)),
            (0.76, 0.62 * h + 0.38 * tail_top + 0.01),
            (0.60, h),
            (0.47, h),
            (0.40, 0.74 * h + lip),
            (0.375, 0.62 * h + lip),
            (0.36, 0.55 * h),
            (0.24, 0.085),
            (0.10, 0.05),
        ]
        floor = [(0.09, 0.03), (0.13, 0.012), (0.22, 0.0), (0.69, 0.0), (0.93, kick)]
        return np.array(roof + floor)

    def parts(self) -> list[Part]:
        """Body and both wings, in car lengths."""
        front = _wing("5414", 0.15, self.front_wing + 2, (0.0, 0.035))
        rear = _wing("6414", 0.16, self.rear_wing + 2, (0.86, 0.27))
        return [Part("body", self.body()), Part("front wing", front), Part("rear wing", rear)]

    def wheels(self) -> tuple[Wheel, Wheel]:
        """Ghost wheels for drawing. They touch the road, below the floor."""
        r = 0.07
        return Wheel(0.225, r - self.ride_height, r), Wheel(0.80, r - self.ride_height, r)

    def setup(self, **changes: Any) -> Setup:
        """Tunnel settings for a car run."""
        base: dict[str, Any] = {
            "ground": "moving", "ride_height": self.ride_height, "size": 0.40, "nose": 0.18,
            "reynolds": 8000.0,
        }  # fmt: skip
        return Setup(**(base | changes))


def _wing(code: str, chord: float, angle: float, at: tuple[float, float]) -> Array:
    """An upside-down airfoil, nose pitched down by ``angle``, with its nose near ``at``."""
    outline = naca4(code, 16)
    outline[:, 1] *= -1
    return np.asarray(geometry.rotate(outline * chord, angle, (chord / 2, 0.0)) + np.array(at))


# ---- turning tunnel numbers into newtons -------------------------------------

# The tunnel is a 2D slice; a real car is 3D. Two things change, and both are estimated
# here rather than simulated. Air leaks in from the sides, so each extra bit of
# downforce is worth less than the last. And pushing air down leaves swirls trailing off
# the edges, which costs "induced" drag that grows with downforce squared. The scale
# factors are chosen so a middling design feels like a real racing car.
DRAG_AREA_SCALE = 3.2
DOWNFORCE_AREA_SCALE = 9.0
SIDE_LEAK = 1.2
INDUCED_DRAG = 0.055
WHEEL_DRAG_AREA = 0.30


def full_size_areas(drag: float, downforce: float) -> tuple[float, float]:
    """Drag area and downforce area in square metres, from slice coefficients."""
    down = DOWNFORCE_AREA_SCALE * downforce / (1 + SIDE_LEAK * max(downforce, 0.0))
    return max(0.2, WHEEL_DRAG_AREA + DRAG_AREA_SCALE * drag + INDUCED_DRAG * down * down), down


@dataclass(frozen=True)
class CarSpec:
    """Everything the lap simulator needs to know."""

    drag_area: float = 1.1
    downforce_area: float = 3.0
    mass: float = 740.0
    power: float = 520_000.0
    grip: float = 1.55
    fuel_burn: float = 1.6
    tyre_wear: float = 0.004

    def __post_init__(self) -> None:
        if self.mass <= 0 or self.power <= 0 or self.grip <= 0 or self.drag_area <= 0:
            raise ValueError("mass, power, grip and drag must all be positive")


def cooling_power(cooling: float, air_density: float = 1.2) -> float:
    """Share of engine power you keep. A hot engine has to be turned down."""
    airflow = (0.25 + cooling) * (air_density / 1.2)
    shortfall = max(0.0, 0.75 - airflow)
    return 1.0 - 0.22 * shortfall / 0.75


def usable_downforce(downforce: float, balance: float) -> float:
    """Downforce the driver can actually lean on.

    ``balance`` says where it pushes: 0 is the nose, 1 the tail. Far from the middle,
    one end of the car slides first and the other end's grip is wasted.
    """
    if downforce <= 0:
        return downforce
    lopsided = max(0.0, abs(balance - 0.55) - 0.10)
    return downforce * (1 - min(0.35, 0.6 * lopsided))


def spec_from_aero(
    design: CarDesign, drag: float, downforce: float, balance: float = 0.55, *,
    air_density: float = 1.2, **changes: Any,
) -> CarSpec:  # fmt: skip
    """Combine a tunnel result with the rest of the car."""
    drag_area, downforce_area = full_size_areas(drag, downforce)
    base = CarSpec(
        drag_area=drag_area,
        downforce_area=usable_downforce(downforce_area, balance),
        mass=725.0 + 150.0 * (design.body_height - 0.14) + 12.0 * design.cooling,
    )
    spec = replace(base, **changes)
    return replace(spec, power=spec.power * cooling_power(design.cooling, air_density))
