"""Price a review queue built from conformal prediction sets, on the repository's cost model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation.costs import CostModel

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ReviewDesk:
    """Illustrative economics of sending a charge to a human."""

    cost_usd: float = 3.0
    """Analyst time per reviewed charge."""
    accuracy: float = 0.9
    """Chance the analyst makes the right call (block a dispute, approve a clean charge)."""

    def __post_init__(self) -> None:
        if self.cost_usd < 0:
            raise ValueError("cost_usd must be >= 0")
        if not 0.0 <= self.accuracy <= 1.0:
            raise ValueError("accuracy must be in [0, 1]")


def review_queue_row_costs(
    queued: npt.ArrayLike,
    y_true: npt.ArrayLike,
    amounts: npt.ArrayLike,
    costs: CostModel,
    desk: ReviewDesk | None = None,
) -> FloatArray:
    """Expected cost of each charge when the ``queued`` ones go to a human and the rest ship.

    A charge that is not queued is approved: a dispute among them costs a chargeback. A queued
    charge pays the desk's cost, then the analyst is right with probability ``accuracy``:
    a disputed charge is blocked (the action cost) or wrongly approved (a chargeback); a clean
    one is approved (free) or wrongly blocked (false decline plus the action cost). Expected
    values rather than draws, so results are deterministic and bootstrappable.
    """
    d = desk or ReviewDesk()
    q = np.asarray(queued, dtype=np.bool_)
    y = np.asarray(y_true, dtype=np.bool_)
    a = np.asarray(amounts, dtype=np.float64)
    if q.shape != y.shape or a.shape != y.shape or y.ndim != 1:
        raise ValueError("queued, y_true and amounts must be 1-D arrays of equal length")
    chargeback = costs.chargeback_cost(a)
    wrongly_blocked = costs.false_decline_cost(a) + costs.action_cost_usd
    approved = np.where(y, chargeback, 0.0)
    reviewed = d.cost_usd + np.where(
        y,
        d.accuracy * costs.action_cost_usd + (1.0 - d.accuracy) * chargeback,
        (1.0 - d.accuracy) * wrongly_blocked,
    )
    return np.asarray(np.where(q, reviewed, approved), dtype=np.float64)
