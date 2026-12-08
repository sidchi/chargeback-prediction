"""Choose a pre-billing action per renewal by expected cost.

For a renewal with dispute probability ``p`` (the calibrated model score) and amount ``a``, the
expected cost of action ``x`` is::

    E[x] = fee_x
         + p · Σ_s w_s · (1 − avoid_x[s]) · C_dispute(x, s, a)      would-be disputers
         + (1 − p) · legit_loss_x · C_loss(x, a)                     customers who would pay

where ``w_s`` is the probability that a dispute on this renewal belongs to segment ``s``, and
``C_dispute`` is the full chargeback cost from :class:`~chargeback_prediction.evaluation.CostModel`,
or only the handling cost when ``x`` shifts liability and the dispute is fraud-coded. The policy
picks the cheapest action per row. With only ``charge`` and ``skip`` this is exactly the
expected-cost block rule from ``cbp evaluate``.

The model scores *whether* a renewal will be disputed. Which action helps depends on *why*, so
the planner also needs ``w``: :class:`CategoryMix` estimates the fraud/consumer split of
disputes as a function of score from the training window, where categories are observed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation import CostModel, expected_cost_decisions
from chargeback_prediction.intervention.effects import ACTIONS, Action, ResponseModel, loss_cost
from chargeback_prediction.reason_codes import DisputeCategory

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Segment:
    """A slice of would-be disputers with one response key and one dispute category."""

    key: str
    """Key into :attr:`ActionResponse.avoid` (a driver or a category)."""
    category: DisputeCategory
    """Decides whether a liability shift applies."""
    weight: FloatArray
    """P(segment | the renewal is disputed), per row."""


def expected_costs(
    model: ResponseModel,
    probabilities: npt.ArrayLike,
    amounts: npt.ArrayLike,
    segments: Sequence[Segment],
    costs: CostModel,
) -> FloatArray:
    """Expected cost of every action for every row, shape ``(n, len(ACTIONS))``."""
    p = np.asarray(probabilities, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    if p.ndim != 1 or a.shape != p.shape:
        raise ValueError("probabilities and amounts must be 1-D arrays of equal length")
    if ((p < 0) | (p > 1) | ~np.isfinite(p)).any():
        raise ValueError("probabilities must be in [0, 1]")
    if any(s.weight.shape != p.shape for s in segments):
        raise ValueError("every segment weight needs one entry per row")
    chargeback = costs.chargeback_cost(a)
    handled = np.full(p.shape, costs.ops_cost_per_dispute_usd)
    out = np.empty((p.size, len(ACTIONS)), dtype=np.float64)
    for j, action in enumerate(ACTIONS):
        r = model[action]
        dispute = np.zeros_like(p)
        for s in segments:
            shifted = r.liability_shift and s.category is DisputeCategory.FRAUD
            dispute += s.weight * (1.0 - r.avoid_rate(s.key)) * (handled if shifted else chargeback)
        out[:, j] = (
            r.fee_usd + p * dispute + (1.0 - p) * r.legit_loss * loss_cost(r.loss_kind, a, costs)
        )
    return out


def cheapest(cost_matrix: FloatArray, allowed: Sequence[Action] = ACTIONS) -> IntArray:
    """Index into :data:`ACTIONS` of the cheapest allowed action per row (ties: earliest)."""
    cols = [ACTIONS.index(a) for a in allowed]
    if not cols:
        raise ValueError("allow at least one action")
    best = np.argmin(cost_matrix[:, cols], axis=1)
    return np.asarray(np.array(cols)[best], dtype=np.int64)


def block_rule_actions(
    probabilities: npt.ArrayLike, amounts: npt.ArrayLike, costs: CostModel
) -> IntArray:
    """The ``cbp evaluate`` expected-cost rule as actions: ``skip`` if blocking, else ``charge``."""
    block = expected_cost_decisions(probabilities, amounts, costs)
    return np.where(block, ACTIONS.index(Action.SKIP), ACTIONS.index(Action.CHARGE)).astype(
        np.int64
    )


@dataclass(frozen=True, slots=True)
class CategoryMix:
    """P(dispute category | disputed, score bin), fit on the training window.

    Scores are binned at quantiles of the *disputed* training rows' scores, so each bin holds
    about the same number of disputes. Each bin's shares are shrunk toward the pooled shares
    with ``prior_strength`` pseudo-disputes, which keeps a thin bin from swinging to 0 or 1.
    """

    categories: tuple[DisputeCategory, ...]
    edges: FloatArray
    """Interior bin edges (``n_bins − 1`` of them)."""
    shares: FloatArray
    """``(n_bins, len(categories))``; rows sum to 1."""
    counts: npt.NDArray[np.int64]
    """Training disputes per bin and category."""

    @classmethod
    def fit(
        cls,
        scores: npt.ArrayLike,
        categories: Sequence[str],
        *,
        n_bins: int = 3,
        prior_strength: float = 5.0,
    ) -> CategoryMix:
        """Fit from the scores and categories of *disputed* training rows."""
        s = np.asarray(scores, dtype=np.float64)
        if s.ndim != 1 or len(categories) != s.size:
            raise ValueError("need one category per score")
        if s.size == 0:
            raise ValueError("need at least one disputed training row to fit a category mix")
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        if prior_strength < 0:
            raise ValueError("prior_strength must be >= 0")
        cats = tuple(sorted({DisputeCategory(c) for c in categories}))
        col = {c: i for i, c in enumerate(cats)}
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)[1:-1]))
        bins = np.digitize(s, edges)
        counts = np.zeros((edges.size + 1, len(cats)), dtype=np.int64)
        for b, c in zip(bins, categories, strict=True):
            counts[b, col[DisputeCategory(c)]] += 1
        pooled = counts.sum(axis=0) / counts.sum()
        shares = (counts + prior_strength * pooled) / (
            counts.sum(axis=1, keepdims=True) + prior_strength
        )
        # A bin can be empty only with prior_strength == 0 and tied quantiles; fall back.
        empty = counts.sum(axis=1) == 0
        shares[empty] = pooled
        return cls(categories=cats, edges=edges, shares=shares, counts=counts)

    def weights(self, scores: npt.ArrayLike) -> Mapping[DisputeCategory, FloatArray]:
        bins = np.digitize(np.asarray(scores, dtype=np.float64), self.edges)
        return {c: self.shares[bins, i] for i, c in enumerate(self.categories)}

    def segments(self, scores: npt.ArrayLike) -> tuple[Segment, ...]:
        """Planner segments: one per category, keyed by the category itself."""
        return tuple(Segment(str(c), c, w) for c, w in self.weights(scores).items())

    def bin_labels(self) -> tuple[str, ...]:
        bounds = [-np.inf, *self.edges.tolist(), np.inf]
        out = []
        for lo, hi in pairwise(bounds):
            if lo == -np.inf:
                out.append(f"< {hi:.1%}")
            elif hi == np.inf:
                out.append(f"≥ {lo:.1%}")
            else:
                out.append(f"{lo:.1%} – {hi:.1%}")
        return tuple(out)
