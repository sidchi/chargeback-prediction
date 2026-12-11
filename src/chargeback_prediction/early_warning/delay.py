"""How long a dispute takes to arrive, given that it arrives at all.

The distribution is estimated only from charges whose dispute window has closed. Estimating it
from every dispute seen so far would be biased short: a recent charge can only have contributed
a fast dispute, because its slow ones have not happened yet (right truncation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DelayDistribution:
    """Piecewise-linear empirical CDF of days from charge to dispute."""

    days: FloatArray
    """Observed delays, sorted."""

    @classmethod
    def fit(cls, delays: FloatArray) -> DelayDistribution:
        if delays.size == 0:
            raise ValueError("need at least one observed delay")
        if np.any(delays < 0) or not np.all(np.isfinite(delays)):
            raise ValueError("delays must be finite and non-negative")
        return cls(days=np.sort(np.asarray(delays, dtype=np.float64)))

    def cdf(self, age_days: FloatArray) -> FloatArray:
        """P(dispute has arrived by ``age_days``); 0 for ages at or below zero."""
        n = self.days.size
        knots = np.concatenate(([0.0], self.days))
        values = np.arange(n + 1, dtype=np.float64) / n
        return np.asarray(np.interp(age_days, knots, values, left=0.0), dtype=np.float64)

    def arrival_between(
        self, p: FloatArray, age_now: FloatArray, age_from: FloatArray, age_to: FloatArray
    ) -> FloatArray:
        """P(disputed between ``age_from`` and ``age_to`` | not disputed by ``age_now``).

        ``p`` is the probability the charge is ever disputed. Having survived to ``age_now``
        without a dispute is evidence: by Bayes the remaining risk is
        ``p (F(to) − F(from)) / (1 − p F(now))``, with ``age_now <= age_from <= age_to``.
        """
        survived = 1.0 - p * self.cdf(age_now)
        mass = p * (self.cdf(age_to) - self.cdf(age_from))
        return np.asarray(np.where(survived > 0, mass / np.maximum(survived, 1e-12), 0.0))
