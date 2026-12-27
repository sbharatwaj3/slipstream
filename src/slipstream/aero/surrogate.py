"""A fast stand-in for the tunnel.

It has seen a few hundred real tunnel runs of different cars. For a new car it
gives a smooth, educated guess in under a millisecond (a "Gaussian process": nearby
cars in dial space get similar answers). Your own tunnel runs are added to what it
knows, so guesses get sharper around the cars you actually test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from slipstream.race.car import DIALS, CarDesign

Array = NDArray[Any]
OUTPUTS = ("drag", "downforce", "balance")


def _to_moment(y: Array) -> Array:
    """Swap balance for "downforce x balance".

    Balance alone jumps about wildly when downforce is near zero (it divides by it);
    the product is smooth, so it is much easier to learn.
    """
    return np.column_stack([y[:, 0], y[:, 1], y[:, 1] * y[:, 2]])


def _to_balance(m: Array) -> Array:
    safe = np.where(m[:, 1] > 0.05, m[:, 1], 1.0)
    balance = np.where(m[:, 1] > 0.05, m[:, 2] / safe, 0.55)
    return np.column_stack([m[:, 0], m[:, 1], np.clip(balance, 0.0, 1.0)])


def _basis(x: Array) -> Array:
    """1, each dial, and each dial squared: the broad trend before fine detail."""
    return np.column_stack([np.ones(len(x)), x, x * x])


def _kernel(a: Array, b: Array, scales: Array) -> Array:
    d = (a[:, None, :] - b[None, :, :]) / scales
    out: Array = np.exp(-0.5 * (d * d).sum(axis=2))
    return out


def _neg_log_likelihood(theta: Array, x: Array, r: Array) -> float:
    scales, noise = np.exp(theta[:-1]), np.exp(theta[-1])
    k = _kernel(x, x, scales) + noise * np.eye(len(x))
    try:
        c = cho_factor(k, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    alpha = cho_solve(c, r)
    variance = float(r @ alpha) / len(x)
    return float(len(x) * np.log(max(variance, 1e-300)) / 2 + np.log(np.diag(c[0])).sum())


def fit_theta(x: Array, y: Array) -> Array:
    """Choose how quickly each output changes with each dial (slow; done once offline)."""
    out = []
    for column in _to_moment(y).T:
        r = _residual(x, column)[1]
        start = np.append(np.zeros(x.shape[1]), np.log(0.1))
        bounds = [(np.log(0.15), np.log(8.0))] * x.shape[1] + [(np.log(1e-3), np.log(2.0))]
        best = minimize(_neg_log_likelihood, start, args=(x, r), method="L-BFGS-B", bounds=bounds)
        out.append(best.x)
    return np.array(out)


def _residual(x: Array, y: Array) -> tuple[Array, Array]:
    basis = _basis(x)
    gram = basis.T @ basis + 1e-6 * np.eye(basis.shape[1])
    weights = np.linalg.solve(gram, basis.T @ y)
    return weights, y - basis @ weights


@dataclass(frozen=True)
class Guess:
    """A predicted result with an honest error bar (one standard deviation)."""

    drag: float
    downforce: float
    balance: float
    drag_error: float
    downforce_error: float


class Surrogate:
    """Predicts drag, downforce and balance from the seven dials."""

    def __init__(self, x: Array, y: Array, theta: Array, own: int = 0) -> None:
        self.x, self.y, self.theta = np.atleast_2d(x), np.atleast_2d(y), theta
        self.own = own
        self._models = []
        smooth = _to_moment(self.y)
        for k in range(smooth.shape[1]):
            weights, r = _residual(self.x, smooth[:, k])
            scales, noise = np.exp(theta[k, :-1]), float(np.exp(theta[k, -1]))
            diagonal = np.full(len(self.x), noise)
            if own:
                diagonal[-own:] = noise * 0.05  # trust the player's own runs most
            factor = cho_factor(_kernel(self.x, self.x, scales) + np.diag(diagonal), lower=True)
            alpha = cho_solve(factor, r)
            variance = max(float(r @ alpha) / len(r), 1e-12)
            self._models.append((weights, scales, factor, alpha, variance, noise))

    def predict(self, x: Array) -> tuple[Array, Array]:
        """Mean and standard deviation for each row of dials (scaled 0..1).

        The third error column belongs to "downforce x balance", not balance itself.
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        means, errors = [], []
        for weights, scales, factor, alpha, variance, _ in self._models:
            k = _kernel(x, self.x, scales)
            means.append(_basis(x) @ weights + k @ alpha)
            spread = 1 - np.einsum("ij,ji->i", k, cho_solve(factor, k.T))
            errors.append(np.sqrt(variance * np.maximum(spread, 1e-9)))
        return _to_balance(np.column_stack(means)), np.column_stack(errors)

    def mean(self, x: Array) -> Array:
        """Just the predictions; quicker when many cars are being compared."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return _to_balance(
            np.column_stack(
                [_basis(x) @ w + _kernel(x, self.x, s) @ a for w, s, _, a, _, _ in self._models]
            )
        )

    def guess(self, design: CarDesign) -> Guess:
        m, e = self.predict(design.vector())
        return Guess(
            max(float(m[0, 0]), 0.02), float(m[0, 1]), float(m[0, 2]),
            float(e[0, 0]), float(e[0, 1]),
        )  # fmt: skip

    def with_runs(self, runs: Sequence[tuple[CarDesign, float, float, float]]) -> Surrogate:
        """A sharper copy that also knows the player's own tunnel runs."""
        if not runs:
            return self
        # Keep the newest answer for each car; older duplicates add nothing.
        unique = {tuple(d.vector().round(4)): (d, a, b, c) for d, a, b, c in runs}
        rows = list(unique.values())[-150:]
        x = np.array([d.vector() for d, *_ in rows])
        y = np.array([[a, b, c] for _, a, b, c in rows])
        base = len(self.x) - self.own
        return Surrogate(
            np.vstack([self.x[:base], x]), np.vstack([self.y[:base], y]), self.theta, len(rows)
        )


def load_dataset() -> tuple[Array, Array, Array, Array | None]:
    """Dials, results, which rows are for training, and fitted settings if present."""
    path = resources.files("slipstream") / "data" / "car_aero.npz"
    with resources.as_file(path) as file, np.load(file) as data:
        theta = data["theta"] if "theta" in data.files else None
        return data["x"], data["y"], data["train"], theta


@lru_cache(maxsize=1)
def default_surrogate() -> Surrogate:
    """The model shipped with the game."""
    x, y, train, theta = load_dataset()
    if theta is None:
        theta = fit_theta(x[train], y[train])
    if x.shape[1] != len(DIALS):
        raise RuntimeError("the shipped tunnel data does not match the car's dials")
    return Surrogate(x[train], y[train], theta)
