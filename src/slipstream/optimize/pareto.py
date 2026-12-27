"""Which designs are worth keeping when you want two things at once?

A design is on the "Pareto front" if nothing else beats it on both drag and
downforce. Everything behind the front is simply a worse deal.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def front(drag: Sequence[float] | Array, downforce: Sequence[float] | Array) -> list[int]:
    """Indices of the best trade-offs, from least drag to most downforce."""
    d, f = np.asarray(drag, dtype=float), np.asarray(downforce, dtype=float)
    if d.shape != f.shape:
        raise ValueError("drag and downforce lists must be the same length")
    out: list[int] = []
    best = -np.inf
    for k in np.lexsort((-f, d)):
        if np.isfinite(d[k]) and f[k] > best:
            out.append(int(k))
            best = float(f[k])
    return out


def dominated_by(index: int, drag: Sequence[float], downforce: Sequence[float]) -> list[int]:
    """Designs that beat this one on both counts."""
    d, f = drag[index], downforce[index]
    return [
        k
        for k in range(len(drag))
        if drag[k] <= d and downforce[k] >= f and (drag[k] < d or downforce[k] > f)
    ]
