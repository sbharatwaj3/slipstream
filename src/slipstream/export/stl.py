"""Turn a side profile into a solid block for 3D printing.

The outline is stretched sideways ("extruded") to a chosen width. The result is a
watertight STL, so slicer programs accept it as is.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slipstream.shapes import geometry
from slipstream.shapes.shape import Shape

Array = NDArray[Any]


def triangulate(poly: Array) -> list[tuple[int, int, int]]:
    """Cut a simple anticlockwise polygon into triangles (ear clipping)."""
    pts = np.asarray(poly, dtype=float)
    left = list(range(len(pts)))
    out: list[tuple[int, int, int]] = []

    def cross(a: int, b: int, c: int) -> float:
        p, q, r = pts[a], pts[b], pts[c]
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    while len(left) > 3:
        flattest, choice = -np.inf, 0
        for k in range(len(left)):
            a, b, c = left[k - 1], left[k], left[(k + 1) % len(left)]
            turn = cross(a, b, c)
            if turn > flattest:
                flattest, choice = turn, k
            if turn <= 1e-14:
                continue
            blocked = any(
                cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0
                for p in left
                if p not in (a, b, c)
            )
            if not blocked:
                choice = k
                break
        k = choice
        out.append((left[k - 1], left[k], left[(k + 1) % len(left)]))
        del left[k]
    out.append((left[0], left[1], left[2]))
    return out


def extrude(outline: Array, length_mm: float, width_mm: float) -> Array:
    """Triangles (N, 3, 3) in millimetres: x along the body, y across, z up."""
    if length_mm <= 0 or width_mm <= 0:
        raise ValueError("length and width must be more than zero")
    poly = geometry.drop_repeats(outline, 1e-6)
    if len(poly) < 3 or not geometry.is_simple(poly):
        raise ValueError("the outline must be a clean loop to print it")
    if geometry.signed_area(poly) < 0:
        poly = poly[::-1]
    poly = poly * length_mm
    caps = triangulate(poly)
    n = len(poly)
    near = np.column_stack([poly[:, 0], np.zeros(n), poly[:, 1]])
    far = near + np.array([0.0, width_mm, 0.0])
    tris = [(near[a], near[b], near[c]) for a, b, c in caps]
    tris += [(far[c], far[b], far[a]) for a, b, c in caps]
    for i in range(n):
        j = (i + 1) % n
        tris += [(near[i], far[i], far[j]), (near[i], far[j], near[j])]
    return np.array(tris, dtype=np.float32)


def write_stl(triangles: Array, path: Path) -> Path:
    """Write a binary STL file."""
    t = np.asarray(triangles, dtype=np.float32)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, size, out=np.zeros_like(normal), where=size > 0)
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    data = np.zeros(len(t), dtype=record)
    data["n"], data["v"] = normal, t
    header = b"Slipstream shape, units mm".ljust(80, b" ")
    path.write_bytes(header + np.uint32(len(t)).tobytes() + data.tobytes())
    return path


def shape_stl(shape: Shape, path: Path, length_mm: float = 120, width_mm: float = 50) -> Path:
    """Export the shape. Wheels become separate discs that overlap the body."""
    problems = shape.problems()
    if problems:
        raise ValueError(" ".join(problems))
    solids: Sequence[Array] = [
        extrude(p.outline, length_mm, width_mm * (1.0 if p.spin is None else 1.06))
        for p in shape.parts()
    ]
    return write_stl(np.concatenate(solids), path)
