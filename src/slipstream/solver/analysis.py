"""Turning raw flow fields into numbers people care about."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def vorticity(ux: Array, uy: Array) -> Array:
    """How fast each bit of air is spinning. Positive is anticlockwise."""
    out: Array = np.gradient(uy, axis=1) - np.gradient(ux, axis=0)
    return out


def pressure_coefficient(rho: Array, u0: float) -> Array:
    """Pressure compared with the incoming air: +1 is fully stopped, negative is suction."""
    out: Array = (rho - 1.0) / 3.0 / (0.5 * u0 * u0)
    return out


def pressure_force(
    rho: Array, labels: NDArray[np.int64], u0: float, length: float
) -> tuple[float, float]:
    """Drag and lift coefficients from pressure alone (the rest is skin friction)."""
    solid = labels > 0
    p = np.where(solid, 0.0, (rho - 1.0) / 3.0)
    fx = float((p[:, :-1] * solid[:, 1:]).sum() - (p[:, 1:] * solid[:, :-1]).sum())
    fy = float((p[:-1] * solid[1:]).sum() - (p[1:] * solid[:-1]).sum())
    scale = 1.0 / (0.5 * u0 * u0 * length)
    return fx * scale, fy * scale


def dominant_frequency(signal: Array) -> tuple[float, float]:
    """Strongest repeating frequency (cycles per sample) and its amplitude."""
    data = np.asarray(signal, dtype=np.float64)
    n = len(data)
    if n < 16:
        return 0.0, 0.0
    data = data - data.mean()
    window = np.hanning(n)
    power = np.abs(np.fft.rfft(data * window))
    power[0] = 0.0
    k = int(np.argmax(power))
    if power[k] < 1e-12 or k in (0, len(power) - 1):
        return 0.0, 0.0
    # Fit a parabola through the peak so we are not stuck on whole FFT bins.
    a, b, c = np.log(power[k - 1 : k + 2] + 1e-30)
    shift = 0.5 * (a - c) / (a - 2 * b + c)
    return float((k + shift) / n), float(4 * power[k] / n)


def strouhal(lift: Array, u0: float, length: float) -> float:
    """Swirl-shedding rate, made unitless: frequency x size / speed."""
    freq, amplitude = dominant_frequency(lift)
    return freq * length / u0 if amplitude > 1e-4 else 0.0


def wake_height(ux: Array, solid: NDArray[np.bool_], u0: float, column: int) -> float:
    """How many cells tall the slow air is at one column."""
    column = int(np.clip(column, 0, ux.shape[1] - 1))
    return float(((ux[:, column] < 0.8 * u0) & ~solid[:, column]).sum())


def recirculation_area(ux: Array, solid: NDArray[np.bool_]) -> float:
    """How many cells hold air that is flowing backwards."""
    return float(((ux < 0) & ~solid).sum())
