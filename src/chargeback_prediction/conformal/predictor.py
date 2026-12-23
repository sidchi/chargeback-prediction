"""Mondrian (class-conditional) split-conformal prediction sets for a dispute-risk score.

A calibrated probability ``p`` says how likely a dispute is, but not how far to trust it. A
conformal predictor wraps the same score in a *set* of labels that contains the true label with
a stated probability, with no assumption about the model or the score's distribution beyond
exchangeability of calibration and test rows.

Nonconformity of label ``k`` is ``1 − P(k | x)``: ``p`` for "clean" and ``1 − p`` for
"dispute". Label ``k`` joins the set when its score is no larger than the finite-sample
``⌈(n_k + 1)(1 − α_k)⌉``-th smallest calibration score *of class k*. Conditioning the threshold
on the class (the "Mondrian" taxonomy) gives the guarantee a payments team actually needs::

    P(dispute ∈ C(x) | the charge is disputed) ≥ 1 − α_dispute
    P(clean   ∈ C(x) | the charge is clean)    ≥ 1 − α_clean

A marginal guarantee would be nearly worthless at a 2% base rate: a predictor that never
includes "dispute" still covers 98% of charges.

Each set is one of four decisions (see :class:`Band`): ``{clean}`` approve, ``{dispute}``
block, ``{clean, dispute}`` the model cannot separate the two at these levels, so review, and
``{}`` neither label conforms, which is also sent to review.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class Band(IntEnum):
    """Decision implied by a prediction set."""

    APPROVE = 0
    """``{clean}``"""
    BLOCK = 1
    """``{dispute}``"""
    REVIEW = 2
    """``{clean, dispute}``: both labels remain plausible."""
    EMPTY = 3
    """``{}``: neither label is plausible at the requested levels."""

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def set_notation(self) -> str:
        return _NOTATION[self]


_LABELS = {
    Band.APPROVE: "approve",
    Band.BLOCK: "block",
    Band.REVIEW: "review (both)",
    Band.EMPTY: "review (empty)",
}
_NOTATION = {
    Band.APPROVE: "{clean}",
    Band.BLOCK: "{dispute}",
    Band.REVIEW: "{clean, dispute}",
    Band.EMPTY: "{}",
}


def conformal_quantile(scores: npt.ArrayLike, coverage: float) -> float:
    """Finite-sample conformal quantile of nonconformity ``scores``.

    The ``⌈(n + 1) · coverage⌉``-th smallest score, or ``inf`` when that rank exceeds ``n``
    (too few calibration rows for the requested coverage: every label then conforms, which is
    the only choice that keeps the guarantee).

    The product is rounded before the ceiling: ``(99 + 1) * 0.9`` is ``90.00000000000001`` in
    floating point, which would silently ask for rank 91.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    if s.ndim != 1:
        raise ValueError("scores must be 1-D")
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be in (0, 1)")
    if np.isnan(s).any():
        raise ValueError("scores must not contain NaN")
    rank = math.ceil(round((s.size + 1) * coverage, 9))
    return float(s[rank - 1]) if rank <= s.size else math.inf


@dataclass(frozen=True, slots=True)
class PredictionSets:
    """Membership of each label in each row's prediction set."""

    has_clean: BoolArray
    has_dispute: BoolArray

    def __len__(self) -> int:
        return int(self.has_clean.size)

    @property
    def bands(self) -> npt.NDArray[np.int64]:
        """:class:`Band` value per row."""
        return np.where(
            self.has_clean,
            np.where(self.has_dispute, Band.REVIEW, Band.APPROVE),
            np.where(self.has_dispute, Band.BLOCK, Band.EMPTY),
        ).astype(np.int64)

    @property
    def sizes(self) -> npt.NDArray[np.int64]:
        return self.has_clean.astype(np.int64) + self.has_dispute.astype(np.int64)

    def covers(self, y: npt.ArrayLike) -> BoolArray:
        """Whether each row's set contains its true label."""
        truth = np.asarray(y, dtype=np.bool_)
        return np.asarray(np.where(truth, self.has_dispute, self.has_clean), dtype=np.bool_)


@dataclass(frozen=True, slots=True)
class ConformalPredictor:
    """Per-class thresholds fitted on a calibration window."""

    alpha_clean: float
    alpha_dispute: float
    q_clean: float
    """Largest ``p`` at which "clean" still conforms (``inf`` if calibration was too small)."""
    q_dispute: float
    """Largest ``1 − p`` at which "dispute" still conforms."""
    n_clean: int
    n_dispute: int

    @classmethod
    def fit(
        cls,
        p_cal: npt.ArrayLike,
        y_cal: npt.ArrayLike,
        *,
        alpha_dispute: float = 0.10,
        alpha_clean: float = 0.10,
    ) -> ConformalPredictor:
        """Calibrate on held-out probabilities and labels (never the model's training rows)."""
        for name, a in (("alpha_dispute", alpha_dispute), ("alpha_clean", alpha_clean)):
            if not 0.0 < a < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        p = np.asarray(p_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.bool_)
        if p.ndim != 1 or p.shape != y.shape:
            raise ValueError("p_cal and y_cal must be 1-D arrays of equal length")
        if ((p < 0) | (p > 1) | ~np.isfinite(p)).any():
            raise ValueError("probabilities must be in [0, 1]")
        return cls(
            alpha_clean=alpha_clean,
            alpha_dispute=alpha_dispute,
            q_clean=conformal_quantile(p[~y], 1.0 - alpha_clean),
            q_dispute=conformal_quantile(1.0 - p[y], 1.0 - alpha_dispute),
            n_clean=int((~y).sum()),
            n_dispute=int(y.sum()),
        )

    @property
    def dispute_cutoff(self) -> float:
        """Score at or above which "dispute" is in the set (``0`` when it always is)."""
        return max(0.0, 1.0 - self.q_dispute)

    @property
    def clean_cutoff(self) -> float:
        """Score at or below which "clean" is in the set (``1`` when it always is)."""
        return min(1.0, self.q_clean)

    @property
    def is_trivial(self) -> bool:
        """A class had too few calibration rows for its level, so its label is always included."""
        return math.isinf(self.q_clean) or math.isinf(self.q_dispute)

    def sets(self, p: npt.ArrayLike) -> PredictionSets:
        """Prediction sets for probabilities ``p``."""
        probs = np.asarray(p, dtype=np.float64)
        if ((probs < 0) | (probs > 1) | ~np.isfinite(probs)).any():
            raise ValueError("probabilities must be in [0, 1]")
        return PredictionSets(
            has_clean=np.asarray(probs <= self.q_clean, dtype=np.bool_),
            has_dispute=np.asarray(1.0 - probs <= self.q_dispute, dtype=np.bool_),
        )
