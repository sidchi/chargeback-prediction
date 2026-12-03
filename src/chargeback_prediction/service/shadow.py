"""Runs the challenger after each ``/v1/score`` response and records both models' scores."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt

from chargeback_prediction.registry import ShadowRecord, ShadowSink
from chargeback_prediction.service.scorer import ShadowScorer

logger = logging.getLogger(__name__)

AMOUNT_FEATURE = "amount_usd"


@dataclass
class ShadowRunner:
    """Challenger plus sink, with counters ``/v1/model`` reports.

    :meth:`run` never raises: a broken challenger is an ops signal (logged, counted), not a
    reason to drop the champion's answer, which by the time this runs has already been sent.
    """

    challenger: ShadowScorer
    sink: ShadowSink
    feature_names: tuple[str, ...]
    records_written: int = 0
    failures: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def run(
        self,
        X: npt.NDArray[np.float64],
        transaction_ids: Sequence[str],
        champion_probabilities: npt.NDArray[np.float64],
        champion_id: str,
    ) -> None:
        try:
            challenger = self.challenger.score(X)
            amounts = X[:, self.feature_names.index(AMOUNT_FEATURE)]
            now = datetime.now(UTC).isoformat()
            records = [
                ShadowRecord(
                    scored_at=now,
                    transaction_id=tid,
                    amount_usd=float(a),
                    champion_id=champion_id,
                    champion_probability=float(pc),
                    challenger_id=self.challenger.model_id,
                    challenger_probability=float(ps),
                )
                for tid, a, pc, ps in zip(
                    transaction_ids, amounts, champion_probabilities, challenger, strict=True
                )
            ]
            self.sink.write(records)
        except Exception:
            logger.exception("shadow scoring failed for challenger %s", self.challenger.model_id)
            with self._lock:
                self.failures += 1
            return
        with self._lock:
            self.records_written += len(records)
