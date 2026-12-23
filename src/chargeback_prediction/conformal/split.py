"""Train / calibration / test split in time order, with a label gap before each later window.

Split-conformal prediction needs a calibration set the model has not seen, drawn as close as
possible to the data the sets will be used on. For disputes that means a *time* split with two
label gaps, because a dispute is filed up to ~120 days after the charge:

::

    ─── train ───┤◀ gap ▶├── calibration ──┤◀ gap ▶├──── test ────▶ time
             train_end   cal_start      cal_end    cutoff

* the model is "trained" at ``cal_start``, so every training label must be final by then;
* the calibration labels must be final by ``cutoff``, when the sets start being used.

Rows in either gap are dropped. Immature rows are never used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from chargeback_prediction.modeling import FeatureMatrix
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS


@dataclass(frozen=True, slots=True)
class ConformalSplit:
    train: FeatureMatrix
    calibration: FeatureMatrix
    test: FeatureMatrix
    train_end: datetime
    """Exclusive upper bound on training ``created_at``."""
    cal_start: datetime
    """Inclusive start of the calibration window; the simulated model-training date."""
    cal_end: datetime
    """Exclusive end of the calibration window (``cutoff`` minus the label gap)."""
    cutoff: datetime
    """Inclusive start of the test window."""
    dropped_in_gaps: int
    dropped_immature: int


def conformal_split(
    matrix: FeatureMatrix,
    *,
    test_fraction: float = 0.25,
    calibration_fraction: float = 0.20,
    label_gap_days: int = MAX_DISPUTE_WINDOW_DAYS,
) -> ConformalSplit:
    """Split mature rows into train, calibration and test windows, oldest to newest.

    Args:
        matrix: Rows sorted by ``created_at`` (guaranteed by :class:`FeatureMatrix`).
        test_fraction: Share of mature rows, newest first, held out for testing.
        calibration_fraction: Share of mature rows immediately before the test window that is
            *nominally* calibration; the gap before the test window then comes out of it.
        label_gap_days: Gap before the calibration window and before the test window.

    Raises:
        ValueError: on bad parameters, or if a window is empty or has no disputes. The default
            synthetic dataset is too short for two 120-day gaps; use ``cbp generate
            --customers 20000 --days 1095``.
    """
    if not 0.0 < test_fraction < 1.0 or not 0.0 < calibration_fraction < 1.0:
        raise ValueError("test_fraction and calibration_fraction must be in (0, 1)")
    if test_fraction + calibration_fraction >= 1.0:
        raise ValueError("test_fraction + calibration_fraction must be < 1")
    if label_gap_days < 0:
        raise ValueError("label_gap_days must be >= 0")

    mature = matrix.subset(matrix.mature)
    if len(mature) < 3:
        raise ValueError("need at least three mature rows to split")
    n = len(mature)
    cutoff = mature.created_at[int(n * (1.0 - test_fraction))]
    cal_start = mature.created_at[int(n * (1.0 - test_fraction - calibration_fraction))]
    gap = timedelta(days=label_gap_days)
    cal_end = cutoff - gap
    train_end = cal_start - gap

    stamps = np.array([t.timestamp() for t in mature.created_at])
    train_mask = stamps < train_end.timestamp()
    cal_mask = (stamps >= cal_start.timestamp()) & (stamps < cal_end.timestamp())
    test_mask = stamps >= cutoff.timestamp()
    parts = (
        ("train", mature.subset(train_mask)),
        ("calibration", mature.subset(cal_mask)),
        ("test", mature.subset(test_mask)),
    )
    for name, part in parts:
        if len(part) == 0:
            raise ValueError(
                f"{name} window is empty after two {label_gap_days}-day label gaps; use a longer "
                "dataset (`cbp generate --customers 20000 --days 1095`) or smaller fractions"
            )
        if not part.y.any():
            raise ValueError(f"{name} window has no disputes; use a larger dataset")
    return ConformalSplit(
        train=parts[0][1],
        calibration=parts[1][1],
        test=parts[2][1],
        train_end=train_end,
        cal_start=cal_start,
        cal_end=cal_end,
        cutoff=cutoff,
        dropped_in_gaps=int(n - train_mask.sum() - cal_mask.sum() - test_mask.sum()),
        dropped_immature=len(matrix) - n,
    )
