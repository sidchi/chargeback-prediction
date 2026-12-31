"""Conformal thresholds that move as dispute labels mature: rolling calibration and ACI.

A split-conformal guarantee assumes calibration and test charges are exchangeable. Traffic
drifts, so a threshold fitted once slowly stops meaning what it promised. This module replays a
stream of scored charges origin by origin and issues sets the way a scheduled job could, using
only labels that had matured by each origin:

``static``
    One calibration window, never updated. The baseline.
``rolling``
    At each origin, refit on the newest ``window`` of matured charges. It forgets old traffic,
    but with a 120-day label delay the newest usable charge is always four months old.
``aci``
    Adaptive Conformal Inference (Gibbs and Candès, 2021). Keep the static calibration scores
    and move the miss rate instead: ``α_t = α_{t-1} + γ · (α − err)``, where ``err`` is the
    observed miss share among the charges whose labels matured since the last update. Missing
    more than promised lowers ``α_t``, which widens the sets.
``rolling+aci``
    Both.

Each class keeps its own miss rate, matching the class-conditional guarantee.

The update follows ACI's delayed-feedback form with one step per origin rather than one per
charge: clean charges outnumber disputes about eighty to one, and a per-charge step would make
the clean threshold swing far more than the dispute one. ``α_t`` is deliberately not clipped to
``[0, 1]``: below 0 every label is included, at 1 or above none is, and the unclipped state is
what gives ACI its long-run error bound.

Nothing here reads a label before it has matured: a charge created at ``s`` informs the sets
issued at origin ``o`` only when ``s < o − label_gap``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from chargeback_prediction.conformal.predictor import PredictionSets, conformal_quantile

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class Scheme(StrEnum):
    STATIC = "static"
    ROLLING = "rolling"
    ACI = "aci"
    ROLLING_ACI = "rolling+aci"

    @property
    def rolls(self) -> bool:
        return self in (Scheme.ROLLING, Scheme.ROLLING_ACI)

    @property
    def adapts(self) -> bool:
        return self in (Scheme.ACI, Scheme.ROLLING_ACI)


@dataclass(frozen=True, slots=True)
class Stream:
    """Matured charges in time order: model score, true label and creation time."""

    p: FloatArray
    y: BoolArray
    stamps: FloatArray
    """``created_at`` as POSIX seconds, non-decreasing."""

    def __post_init__(self) -> None:
        if self.p.ndim != 1 or self.p.shape != self.y.shape or self.p.shape != self.stamps.shape:
            raise ValueError("p, y and stamps must be 1-D arrays of equal length")
        if np.any(np.diff(self.stamps) < 0):
            raise ValueError("stamps must be sorted")
        if ((self.p < 0) | (self.p > 1) | ~np.isfinite(self.p)).any():
            raise ValueError("probabilities must be in [0, 1]")

    def index(self, stamp: float) -> int:
        """First row created at or after ``stamp``."""
        return int(np.searchsorted(self.stamps, stamp, side="left"))


@dataclass(frozen=True, slots=True)
class Step:
    """Sets issued for the charges of one window, and the thresholds in force."""

    origin: float
    rows: slice
    """Rows of the stream in ``[origin, next origin)``."""
    alpha_dispute: float
    alpha_clean: float
    q_dispute: float
    q_clean: float
    calibration_rows: int
    sets: PredictionSets


def _threshold(scores: FloatArray, alpha: float) -> float:
    """Conformal quantile that also accepts an adapted ``alpha`` outside ``(0, 1)``."""
    if alpha <= 0.0:
        return math.inf
    if alpha >= 1.0:
        return -math.inf
    return conformal_quantile(scores, 1.0 - alpha)


def replay(
    stream: Stream,
    scheme: Scheme,
    origins: Sequence[float],
    *,
    step_seconds: float,
    label_gap_seconds: float,
    calibration: tuple[float, float],
    alpha_dispute: float = 0.10,
    alpha_clean: float = 0.10,
    gamma: float = 0.05,
) -> tuple[Step, ...]:
    """Issue prediction sets for each ``[origin, origin + step)`` window under ``scheme``.

    Args:
        calibration: ``[start, end)`` of the static window. A rolling scheme keeps its width and
            slides its end to ``origin − label_gap``.
        gamma: ACI step size, used only by adaptive schemes.

    Raises:
        ValueError: on bad parameters, origins that are not increasing, a first origin that
            would need labels not yet matured, or a calibration window missing a class.
    """
    for name, alpha in (("alpha_dispute", alpha_dispute), ("alpha_clean", alpha_clean)):
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"{name} must be in (0, 1)")
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if step_seconds <= 0 or label_gap_seconds < 0:
        raise ValueError("step must be > 0 and the label gap >= 0")
    start, end = calibration
    if end <= start:
        raise ValueError("the calibration window is empty")
    if not origins or any(b <= a for a, b in itertools.pairwise(origins)):
        raise ValueError("origins must be non-empty and increasing")
    if origins[0] - label_gap_seconds < end:
        raise ValueError("calibration labels have not matured by the first origin")

    targets = np.array([alpha_clean, alpha_dispute])
    state = targets.copy()  # indexed by label: 0 clean, 1 dispute
    has = np.zeros((2, stream.p.size), dtype=np.bool_)  # membership as issued
    first_issued = consumed = stream.index(origins[0])
    steps: list[Step] = []
    for origin in origins:
        known = origin - label_gap_seconds
        if scheme.adapts:
            # Feedback: sets issued earlier whose labels have matured since the last update,
            # judged as they were issued, not as today's thresholds would judge them.
            upto = max(first_issued, stream.index(known))
            upto = min(upto, stream.index(origin))
            for label in (0, 1):
                mine = stream.y[consumed:upto] == bool(label)
                if mine.any():
                    miss = float((~has[label, consumed:upto][mine]).mean())
                    state[label] += gamma * (targets[label] - miss)
            consumed = upto

        lo, hi = (known - (end - start), known) if scheme.rolls else (start, end)
        cal = slice(stream.index(lo), stream.index(hi))
        p_cal, y_cal = stream.p[cal], stream.y[cal]
        if not y_cal.any() or y_cal.all():
            raise ValueError("a calibration window needs at least one dispute and one clean charge")
        q_clean = _threshold(p_cal[~y_cal], float(state[0]))
        q_dispute = _threshold(1.0 - p_cal[y_cal], float(state[1]))

        rows = slice(stream.index(origin), stream.index(origin + step_seconds))
        p = stream.p[rows]
        sets = PredictionSets(has_clean=p <= q_clean, has_dispute=1.0 - p <= q_dispute)
        has[0, rows], has[1, rows] = sets.has_clean, sets.has_dispute
        steps.append(
            Step(
                origin=origin,
                rows=rows,
                alpha_dispute=float(state[1]),
                alpha_clean=float(state[0]),
                q_dispute=q_dispute,
                q_clean=q_clean,
                calibration_rows=int(y_cal.size),
                sets=sets,
            )
        )
    return tuple(steps)
