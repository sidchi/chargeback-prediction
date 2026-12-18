"""Exact calibration test and multiple-testing correction for small segments.

The aggregate monitor uses a normal approximation, which is fine for thousands of charges. A
segment may expect three disputes, where the normal tail is badly wrong, so segments are tested
against the exact distribution of a sum of independent Bernoulli(p_i): the Poisson-binomial.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def poisson_binomial_pmf(p: npt.ArrayLike, max_k: int) -> npt.NDArray[np.float64]:
    """``P(X = k)`` for ``k = 0..max_k``, where ``X`` is a sum of Bernoulli(``p_i``).

    Exact dynamic programme in O(n · max_k). Truncating at ``max_k`` does not affect the
    returned entries, because probability mass only ever moves upwards.
    """
    probs = np.asarray(p, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError("p must be 1-D")
    if ((probs < 0) | (probs > 1) | ~np.isfinite(probs)).any():
        raise ValueError("probabilities must be in [0, 1]")
    if max_k < 0:
        raise ValueError("max_k must be >= 0")
    pmf = np.zeros(max_k + 1, dtype=np.float64)
    pmf[0] = 1.0
    for pi in probs:
        shifted = pmf[:-1] * pi
        pmf *= 1.0 - pi
        pmf[1:] += shifted
    return pmf


def calibration_p_value(observed: int, p: npt.ArrayLike) -> float:
    """Exact two-sided p-value for ``observed`` disputes under predicted probabilities ``p``.

    Twice the smaller tail, capped at 1. Only the pmf up to ``observed`` is needed, since the
    upper tail is ``1 - P(X < observed)``; for tails too small for that subtraction the pmf is
    extended and summed directly.
    """
    probs = np.asarray(p, dtype=np.float64)
    if not 0 <= observed <= probs.size:
        raise ValueError(f"observed must be in [0, {probs.size}], got {observed}")
    head = poisson_binomial_pmf(probs, observed)
    lower = float(head.sum())
    upper = 1.0 - float(head[:-1].sum())
    if upper < 1e-9:
        full = poisson_binomial_pmf(probs, min(probs.size, observed + 200))
        upper = float(full[observed:].sum())
    return min(1.0, 2.0 * min(lower, upper))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order.

    Controls the family-wise error rate under any dependence between the tests, which matters
    here: the same charge appears once in every dimension.
    """
    m = len(p_values)
    if any(not 0.0 <= x <= 1.0 for x in p_values):
        raise ValueError("p-values must be in [0, 1]")
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: p_values[j])):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
