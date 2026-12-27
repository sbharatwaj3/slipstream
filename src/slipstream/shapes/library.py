"""Ready-made original shapes, so nobody starts from a blank page."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from slipstream.shapes.naca import naca4
from slipstream.shapes.shape import Shape, Wheel

_WHEELS = (Wheel(0.19, 0.068, 0.068), Wheel(0.80, 0.068, 0.068))


def airfoil(code: str, inverted: bool = False) -> Shape:
    shape = Shape.from_array(f"NACA {code}", naca4(code), smooth=False, kind="wing")
    if inverted:
        flipped = shape.flipped()
        return Shape(f"{shape.name} (inverted)", flipped.points, smooth=False, kind="wing")
    return shape


def cylinder() -> Shape:
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = np.column_stack([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)])
    return Shape.from_array("Round pole", pts, smooth=False, notes="Sheds a swinging swirl trail.")


def brick() -> Shape:
    pts = [(0, 0), (1, 0), (1, 0.5), (0, 0.5)]
    return Shape.from_array(
        "Brick", pts, smooth=False, notes="The worst thing to push through air."
    )


def teardrop() -> Shape:
    return Shape(
        "Teardrop",
        ((0.0, 0.16), (0.08, 0.05), (0.28, 0.0), (0.6, 0.07), (1.0, 0.16), (0.6, 0.25),
         (0.28, 0.32), (0.08, 0.27)),
        notes="Blunt nose, long tail: the air closes up gently behind it.",
    )  # fmt: skip


def hatchback() -> Shape:
    return Shape(
        "Pebble hatchback",
        ((0.0, 0.06), (0.02, 0.15), (0.24, 0.20), (0.40, 0.32), (0.70, 0.335), (0.93, 0.30),
         (0.995, 0.18), (0.99, 0.06), (0.75, 0.045), (0.25, 0.045)),
        kind="car", wheels=_WHEELS, notes="A blunt tail means a big wake.",
    )  # fmt: skip


def fastback() -> Shape:
    return Shape(
        "Swoop fastback",
        ((0.0, 0.08), (0.05, 0.14), (0.27, 0.19), (0.44, 0.285), (0.58, 0.29), (0.80, 0.225),
         (0.985, 0.18), (0.99, 0.09), (0.75, 0.045), (0.22, 0.045)),
        kind="car", wheels=_WHEELS, notes="The sloping roof lets the air reattach.",
    )  # fmt: skip


def wedge() -> Shape:
    return Shape(
        "Doorstop wedge",
        ((0.0, 0.04), (0.02, 0.07), (0.35, 0.15), (0.55, 0.24), (0.68, 0.245), (0.97, 0.20),
         (0.995, 0.13), (0.98, 0.09), (0.72, 0.04), (0.3, 0.035)),
        kind="car", wheels=_WHEELS, notes="Low nose, upswept floor at the back.",
    )  # fmt: skip


def box_van() -> Shape:
    return Shape.from_array(
        "Parcel van",
        [(0.0, 0.05), (0.0, 0.2), (0.1, 0.24), (0.18, 0.42), (1.0, 0.42), (1.0, 0.05)],
        smooth=False, kind="car", wheels=_WHEELS, notes="Lots of room, lots of drag.",
    )  # fmt: skip


def prototype() -> Shape:
    return Shape(
        "Lowline racer",
        ((0.0, 0.035), (0.03, 0.07), (0.17, 0.145), (0.31, 0.115), (0.44, 0.205), (0.55, 0.205),
         (0.80, 0.150), (0.985, 0.135), (0.99, 0.105), (0.86, 0.04), (0.62, 0.025), (0.2, 0.025)),
        kind="car", wheels=_WHEELS, notes="A closed-wheel racer with a diffuser.",
    )  # fmt: skip


def diffuser() -> Shape:
    return Shape.from_array(
        "Diffuser block",
        [(0.0, 0.06), (0.05, 0.02), (0.12, 0.0), (0.62, 0.0), (1.0, 0.1), (1.0, 0.2), (0.12, 0.2),
         (0.03, 0.14)],
        smooth=False, kind="floor", notes="Run it near a moving floor: the ramp sucks it down.",
    )  # fmt: skip


def spoiler() -> Shape:
    return Shape.from_array(
        "Lip spoiler",
        [(0.0, 0.0), (1.0, 0.0), (1.0, 0.34), (0.93, 0.34), (0.86, 0.16), (0.5, 0.12), (0.0, 0.1)],
        smooth=False, kind="spoiler", notes="The kick at the back slows air on top.",
    )  # fmt: skip


BUILTIN: dict[str, Callable[[], Shape]] = {
    "Round pole": cylinder,
    "Brick": brick,
    "Teardrop": teardrop,
    "NACA 0012": lambda: airfoil("0012"),
    "NACA 2412": lambda: airfoil("2412"),
    "NACA 4412": lambda: airfoil("4412"),
    "NACA 6412 (inverted)": lambda: airfoil("6412", inverted=True),
    "Pebble hatchback": hatchback,
    "Swoop fastback": fastback,
    "Doorstop wedge": wedge,
    "Parcel van": box_van,
    "Lowline racer": prototype,
    "Diffuser block": diffuser,
    "Lip spoiler": spoiler,
}


def builtin(name: str) -> Shape:
    """Look up a ready-made shape by name."""
    try:
        return BUILTIN[name]()
    except KeyError:
        raise KeyError(f"no built-in shape called {name!r}") from None
