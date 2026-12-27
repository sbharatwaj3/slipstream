"""Small polygon toolbox. A polygon is an (N, 2) array; the last point joins the first."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def signed_area(poly: Array) -> float:
    """Area, positive when the points run anticlockwise."""
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def centroid(poly: Array) -> Array:
    x, y = poly[:, 0], poly[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = cross.sum() / 2
    if abs(area) < 1e-12:
        return np.asarray(poly.mean(axis=0))
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6 * area)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6 * area)
    return np.array([cx, cy])


def rotate(poly: Array, degrees: float, pivot: tuple[float, float] = (0.0, 0.0)) -> Array:
    """Turn anticlockwise around ``pivot``."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    p = np.asarray(pivot, dtype=np.float64)
    out: Array = (np.asarray(poly, dtype=np.float64) - p) @ np.array([[c, s], [-s, c]]) + p
    return out


def is_simple(poly: Array, tolerance: float = 1e-12) -> bool:
    """True when no two edges cross, i.e. the outline is a clean loop."""
    pts = np.asarray(poly, dtype=np.float64)
    n = len(pts)
    if n < 3 or not np.isfinite(pts).all():
        return False
    a, b = pts, np.roll(pts, -1, axis=0)
    d = b - a
    # orient[i, j]: which side of edge i the start of edge j is on
    rel = a[None, :, :] - a[:, None, :]
    side = d[:, None, 0] * rel[:, :, 1] - d[:, None, 1] * rel[:, :, 0]
    side_end = np.roll(side, -1, axis=1)
    straddles = side * side_end < -tolerance * tolerance
    crossing = straddles & straddles.T
    idx = np.arange(n)
    gap = np.abs(idx[:, None] - idx[None, :])
    crossing[(gap <= 1) | (gap == n - 1)] = False
    return not bool(crossing.any())


def contains(poly: Array, xs: Array, ys: Array) -> NDArray[np.bool_]:
    """Which points are inside (even-odd rule)."""
    pts = np.asarray(poly, dtype=np.float64)
    inside = np.zeros(np.broadcast(xs, ys).shape, dtype=bool)
    x0, y0 = pts[-1]
    for x1, y1 in pts:
        if y0 != y1:
            spans = (y0 > ys) != (y1 > ys)
            inside ^= spans & (xs < (x1 - x0) * (ys - y0) / (y1 - y0) + x0)
        x0, y0 = x1, y1
    return inside


def closed_spline(control: Array, per_segment: int = 12) -> Array:
    """A smooth loop through every control point (centripetal Catmull-Rom)."""
    p = np.asarray(control, dtype=np.float64)
    n = len(p)
    if n < 3:
        raise ValueError("a spline loop needs at least 3 control points")
    p0, p1, p2, p3 = np.roll(p, 1, axis=0), p, np.roll(p, -1, axis=0), np.roll(p, -2, axis=0)

    def knot(a: Array, b: Array) -> Array:
        out: Array = np.maximum(np.linalg.norm(b - a, axis=1), 1e-9) ** 0.5
        return out

    t1 = knot(p0, p1)
    t2 = t1 + knot(p1, p2)
    t3 = t2 + knot(p2, p3)
    s = np.arange(per_segment) / per_segment
    t = t1[:, None] + (t2 - t1)[:, None] * s
    t0 = np.zeros(n)

    def mix(a: Array, b: Array, ta: Array, tb: Array) -> Array:
        w = ((t - ta[:, None]) / (tb - ta)[:, None])[..., None]
        return np.asarray(a * (1 - w) + b * w)

    a1 = mix(p0[:, None], p1[:, None], t0, t1)
    a2 = mix(p1[:, None], p2[:, None], t1, t2)
    a3 = mix(p2[:, None], p3[:, None], t2, t3)
    b1 = mix(a1, a2, t0, t2)
    b2 = mix(a2, a3, t1, t3)
    return np.asarray(mix(b1, b2, t1, t2).reshape(-1, 2))


def normalise(poly: Array, flip_y: bool = False) -> Array:
    """Scale so the shape is 1 long, starting at x = 0 and resting on y = 0."""
    p = np.array(poly, dtype=np.float64)
    if flip_y:
        p[:, 1] = -p[:, 1]
    width = np.ptp(p[:, 0])
    if width <= 0:
        raise ValueError("the shape has no length")
    p -= p.min(axis=0)
    out: Array = p / width
    return out


def drop_repeats(poly: Array, tolerance: float = 1e-9) -> Array:
    """Remove points that sit on top of the one before (including last = first)."""
    p = np.asarray(poly, dtype=np.float64)
    keep = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > tolerance
    if not keep.any():
        return np.asarray(p[:1])
    return np.asarray(p[keep])
