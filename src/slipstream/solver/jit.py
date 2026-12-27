"""Numba if we have it, plain Python functions if we do not.

``SLIPSTREAM_NO_NUMBA=1`` forces the NumPy fallback, which is handy for tests.
Compiled code is cached in ``~/.slipstream/cache`` so the first launch is the
only slow one.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any, TypeVar

from slipstream import paths

F = TypeVar("F", bound=Callable[..., Any])

HAVE_NUMBA = False
_numba: Any = None

if not os.environ.get("SLIPSTREAM_NO_NUMBA"):
    os.environ.setdefault("NUMBA_CACHE_DIR", str(paths.cache() / "numba"))
    try:
        import numba as _numba

        HAVE_NUMBA = True
    except ImportError:
        pass

# Numba's fallback thread pool must never be entered from two threads at once.
KERNEL_LOCK = threading.RLock()

prange: Any = _numba.prange if HAVE_NUMBA else range


def njit(*, parallel: bool = False, inline: bool = False) -> Callable[[F], F]:
    """Compile a function with Numba, or return it untouched when Numba is missing."""

    def wrap(func: F) -> F:
        if not HAVE_NUMBA:
            return func
        options: dict[str, Any] = {"nogil": True, "cache": True, "parallel": parallel}
        if inline:
            options = {"inline": "always", "cache": True}
        compiled: F = _numba.njit(**options)(func)
        return compiled

    return wrap


def set_threads(count: int) -> None:
    """Limit how many CPU cores the solver may use."""
    if HAVE_NUMBA:
        _numba.set_num_threads(max(1, min(count, _numba.config.NUMBA_NUM_THREADS)))
