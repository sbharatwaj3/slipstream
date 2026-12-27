"""CMA-ES: a search method that learns which way is "downhill" by trial.

Each round it tries a cloud of guesses, keeps the better half, then moves and
reshapes the cloud toward them. No formulas for the slope are needed, which suits a
wind tunnel perfectly. Standard algorithm (Hansen, "The CMA Evolution Strategy").
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


class CMAES:
    """Ask for guesses, tell it the scores (lower is better), repeat."""

    def __init__(self, start: Array, sigma: float, *, population: int | None = None,
                 seed: int = 0) -> None:  # fmt: skip
        self.mean = np.asarray(start, dtype=float).copy()
        n = self.n = len(self.mean)
        if n == 0 or sigma <= 0:
            raise ValueError("need at least one variable and a positive step size")
        self.sigma = float(sigma)
        self.size = max(4, population or 4 + int(3 * np.log(n)))
        self.rng = np.random.default_rng(seed)
        mu = self.size // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.weights = w / w.sum()
        self.mu_eff = 1 / float((self.weights**2).sum())
        m = self.mu_eff
        self.c_sigma = (m + 2) / (n + m + 5)
        self.d_sigma = 1 + 2 * max(0.0, float(np.sqrt((m - 1) / (n + 1))) - 1) + self.c_sigma
        self.c_c = (4 + m / n) / (n + 4 + 2 * m / n)
        self.c_1 = 2 / ((n + 1.3) ** 2 + m)
        self.c_mu = min(1 - self.c_1, 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.p_sigma, self.p_c = np.zeros(n), np.zeros(n)
        self.cov = np.eye(n)
        self.generation = 0
        self._decompose()

    def _decompose(self) -> None:
        self.cov = (self.cov + self.cov.T) / 2
        values, self.basis = np.linalg.eigh(self.cov)
        self.scale = np.sqrt(np.maximum(values, 1e-20))

    def ask(self) -> Array:
        """A cloud of new guesses, one per row."""
        z = self.rng.standard_normal((self.size, self.n))
        out: Array = self.mean + self.sigma * (z * self.scale) @ self.basis.T
        return out

    def tell(self, guesses: Array, scores: Array) -> None:
        """Learn from the scores."""
        order = np.argsort(np.nan_to_num(np.asarray(scores, dtype=float), nan=np.inf))
        best = np.asarray(guesses)[order[: len(self.weights)]]
        steps = (best - self.mean) / self.sigma
        move = self.weights @ steps
        self.mean = self.mean + self.sigma * move
        whitened = self.basis @ ((self.basis.T @ move) / self.scale)
        self.generation += 1
        c = self.c_sigma
        self.p_sigma = (1 - c) * self.p_sigma + np.sqrt(c * (2 - c) * self.mu_eff) * whitened
        length = float(np.linalg.norm(self.p_sigma))
        steady = (
            length / np.sqrt(1 - (1 - c) ** (2 * self.generation))
            < (1.4 + 2 / (self.n + 1)) * self.chi
        )
        self.p_c = (1 - self.c_c) * self.p_c
        if steady:
            self.p_c = self.p_c + np.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff) * move
        old = 0.0 if steady else self.c_c * (2 - self.c_c)
        self.cov = (
            (1 - self.c_1 - self.c_mu + self.c_1 * old) * self.cov
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * (steps.T * self.weights) @ steps
        )
        self.sigma *= float(np.exp(min(1.0, (c / self.d_sigma) * (length / self.chi - 1))))
        self._decompose()
