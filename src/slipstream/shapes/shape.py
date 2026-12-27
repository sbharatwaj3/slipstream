"""The Shape type: what the designer edits and the library stores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes import geometry

Array = NDArray[Any]
Point = tuple[float, float]


@dataclass(frozen=True)
class Wheel:
    """A round wheel: centre and radius in car lengths."""

    x: float
    y: float
    radius: float

    def outline(self, count: int = 40) -> Array:
        a = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return np.column_stack([self.x + self.radius * np.cos(a), self.y + self.radius * np.sin(a)])


@dataclass(frozen=True)
class Part:
    """One solid piece in the tunnel. ``spin`` is (cx, cy, radius) for a rolling wheel."""

    name: str
    outline: Array
    spin: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Shape:
    """A side-on outline. x runs from nose (0) to tail (1), y is up, 1 unit = its length.

    If ``smooth`` is true, ``points`` are spline control points; otherwise corners.
    """

    name: str
    points: tuple[Point, ...]
    smooth: bool = True
    kind: str = "body"
    wheels: tuple[Wheel, ...] = ()
    tags: tuple[str, ...] = ()
    notes: str = ""

    @classmethod
    def from_array(cls, name: str, points: Array | Sequence[Point], **extra: Any) -> Shape:
        pts = tuple((round(float(x), 6), round(float(y), 6)) for x, y in points)
        return cls(name=name, points=pts, **extra)

    @property
    def array(self) -> Array:
        return np.array(self.points, dtype=np.float64).reshape(-1, 2)

    def outline(self) -> Array:
        """The drawn edge as a dense polygon."""
        if self.smooth and len(self.points) >= 3:
            return geometry.closed_spline(self.array)
        return self.array

    def problems(self) -> list[str]:
        """Plain-English reasons this shape cannot go in the tunnel (empty when fine)."""
        if len(self.points) < 3:
            return ["It needs at least 3 points to enclose any space."]
        edge = self.outline()
        found = []
        if not np.isfinite(edge).all():
            return ["Some points are not real numbers."]
        if not geometry.is_simple(edge):
            found.append("The outline crosses over itself.")
        if abs(geometry.signed_area(edge)) < 1e-4:
            found.append("It is too thin: there is almost nothing inside.")
        return found

    @property
    def valid(self) -> bool:
        return not self.problems()

    def parts(self) -> list[Part]:
        out = [Part(self.kind, self.outline())]
        names = ("front wheel", "rear wheel")
        for k, w in enumerate(self.wheels):
            label = names[k] if k < 2 else f"wheel {k + 1}"
            out.append(Part(label, w.outline(), (w.x, w.y, w.radius)))
        return out

    # ---- safe edits: each returns a valid shape, or this one unchanged ------

    def move_point(self, index: int, x: float, y: float) -> Shape:
        """Move a control point as far toward (x, y) as the shape stays valid."""
        if not 0 <= index < len(self.points):
            raise IndexError("no such control point")
        ox, oy = self.points[index]
        x, y = float(np.clip(x, -0.5, 1.5)), float(np.clip(y, -0.5, 1.5))
        fraction = 1.0
        for _ in range(7):
            pts = list(self.points)
            pts[index] = (
                round(ox + fraction * (x - ox), 6),
                round(oy + fraction * (y - oy), 6),
            )
            candidate = replace(self, points=tuple(pts))
            if candidate.valid:
                return candidate
            fraction /= 2
        return self

    def add_point(self, x: float, y: float) -> Shape:
        """Insert a control point into the nearest edge."""
        pts = self.array
        if len(pts) < 3:
            return replace(self, points=(*self.points, (x, y)))
        a, b = pts, np.roll(pts, -1, axis=0)
        ab = b - a
        t = np.clip(((np.array([x, y]) - a) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
        dist = np.linalg.norm(a + t[:, None] * ab - np.array([x, y]), axis=1)
        k = int(np.argmin(dist)) + 1
        new = (*self.points[:k], (round(x, 6), round(y, 6)), *self.points[k:])
        candidate = replace(self, points=new)
        return candidate if candidate.valid or not self.valid else self

    def remove_point(self, index: int) -> Shape:
        """Delete a control point if at least 3 remain and the shape stays valid."""
        if len(self.points) <= 3:
            return self
        candidate = replace(self, points=self.points[:index] + self.points[index + 1 :])
        return candidate if candidate.valid or not self.valid else self

    def nearest_point(self, x: float, y: float) -> tuple[int, float]:
        """Index of the closest control point and how far away it is."""
        if not self.points:
            return -1, float("inf")
        d = np.linalg.norm(self.array - np.array([x, y]), axis=1)
        k = int(np.argmin(d))
        return k, float(d[k])

    def flipped(self) -> Shape:
        """Upside down. A wing that lifts becomes a wing that pushes down."""
        top = max((y for _, y in self.points), default=0.0)
        low = min((y for _, y in self.points), default=0.0)
        return replace(self, points=tuple((x, round(top + low - y, 6)) for x, y in self.points))

    # ---- storage -------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "points": [list(p) for p in self.points],
            "smooth": self.smooth,
            "kind": self.kind,
            "wheels": [[w.x, w.y, w.radius] for w in self.wheels],
            "tags": list(self.tags),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Shape:
        return cls(
            name=str(data["name"]),
            points=tuple((float(x), float(y)) for x, y in data["points"]),
            smooth=bool(data.get("smooth", True)),
            kind=str(data.get("kind", "body")),
            wheels=tuple(Wheel(*map(float, w)) for w in data.get("wheels", [])),
            tags=tuple(str(t) for t in data.get("tags", [])),
            notes=str(data.get("notes", "")),
        )
