"""A conformal calibration that can be stored with a model version and served.

``cbp conformal`` asks whether prediction sets *would* work: it trains its own model and scores a
test window. This module is the deployable half: thresholds fitted for one already-trained
artifact, on a window of traffic that artifact never saw, carrying everything needed to apply
them, audit them and check later that they still hold.

The window is half-open, ``[start, end)``, and ``end`` matters as much as the thresholds: rows
before it were used to choose them, so only rows from ``end`` onwards can test them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from chargeback_prediction.conformal.predictor import ConformalPredictor
from chargeback_prediction.modeling import Classifier, FeatureMatrix, predict_risk

CALIBRATION_ID_LENGTH = 12


@dataclass(frozen=True, slots=True)
class ConformalCalibration:
    """Thresholds for one model artifact, plus the window they were fitted on."""

    model_sha256: str
    """The artifact these thresholds belong to; they mean nothing for any other."""
    predictor: ConformalPredictor
    start: datetime
    """Inclusive start of the calibration window."""
    end: datetime
    """Exclusive end: the first instant whose rows can test the thresholds."""

    @property
    def calibration_id(self) -> str:
        """``cal@1a2b3c4d5e6f``: content hash, returned with decisions for audit."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"cal@{digest[:CALIBRATION_ID_LENGTH]}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. An infinite threshold (label always included) is ``null``."""
        p = self.predictor
        return {
            "model_sha256": self.model_sha256,
            "alpha_dispute": p.alpha_dispute,
            "alpha_clean": p.alpha_clean,
            "q_dispute": None if math.isinf(p.q_dispute) else p.q_dispute,
            "q_clean": None if math.isinf(p.q_clean) else p.q_clean,
            "n_dispute": p.n_dispute,
            "n_clean": p.n_clean,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConformalCalibration:
        def threshold(value: float | None) -> float:
            return math.inf if value is None else float(value)

        return cls(
            model_sha256=str(data["model_sha256"]),
            predictor=ConformalPredictor(
                alpha_clean=float(data["alpha_clean"]),
                alpha_dispute=float(data["alpha_dispute"]),
                q_clean=threshold(data["q_clean"]),
                q_dispute=threshold(data["q_dispute"]),
                n_clean=int(data["n_clean"]),
                n_dispute=int(data["n_dispute"]),
            ),
            start=datetime.fromisoformat(data["start"]),
            end=datetime.fromisoformat(data["end"]),
        )


def calibrate_model(
    model: Classifier,
    matrix: FeatureMatrix,
    *,
    model_sha256: str,
    train_end: datetime,
    since: datetime,
    until: datetime | None = None,
    alpha_dispute: float = 0.10,
    alpha_clean: float = 0.10,
) -> ConformalCalibration:
    """Fit thresholds for ``model`` on the matured rows of ``matrix`` in ``[since, until)``.

    Args:
        train_end: Exclusive end of the model's training data. A window that reaches back before
            it would calibrate on in-sample scores, which are optimistic, and is refused.
        until: Exclusive end of the window; rows from here on are left for coverage tracking.
            Default: every matured row from ``since``.

    Raises:
        ValueError: for a window that overlaps training, or that has no matured dispute or no
            matured clean charge.
    """
    if since < train_end:
        raise ValueError(
            f"calibration cannot start before the end of training ({train_end:%Y-%m-%d}): "
            "in-sample scores would break the coverage guarantee"
        )
    if until is not None and until <= since:
        raise ValueError("the calibration window is empty: `until` must be after `since`")
    stamps = np.array([t.timestamp() for t in matrix.created_at])
    mask = matrix.mature & (stamps >= since.timestamp())
    if until is not None:
        mask &= stamps < until.timestamp()
    window = matrix.subset(mask)
    if not window.y.any() or window.y.all():
        raise ValueError(
            f"the calibration window has {len(window)} matured rows and needs at least one "
            "dispute and one clean charge; widen it or use a longer history"
        )
    predictor = ConformalPredictor.fit(
        predict_risk(model, window.X),
        window.y,
        alpha_dispute=alpha_dispute,
        alpha_clean=alpha_clean,
    )
    # End at the last row actually used, not at `until`: rows that had not matured yet took no
    # part in the thresholds, so they are still fair test data once their labels arrive.
    end = window.created_at[-1] + timedelta(microseconds=1)
    return ConformalCalibration(
        model_sha256=model_sha256, predictor=predictor, start=since, end=end
    )
