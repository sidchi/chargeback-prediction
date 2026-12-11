"""Charges and dispute arrivals as arrays, with the point-in-time view a forecast is allowed.

:class:`History` holds everything that ever happened; :meth:`History.known_at` is the only way
the forecaster looks at it. That view drops charges made at or after the as-of instant and hides
disputes filed at or after it, so a backtest cannot peek at the future by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt

from chargeback_prediction.features import build_features
from chargeback_prediction.reason_codes import DisputeCategory, Network
from chargeback_prediction.synthetic.generator import SyntheticDataset

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

SECONDS_PER_DAY = 86_400.0


def to_days(moment: datetime) -> float:
    """Days since the Unix epoch, the time axis every array here uses."""
    if moment.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return moment.timestamp() / SECONDS_PER_DAY


@dataclass(frozen=True, slots=True)
class History:
    """One row per approved charge, sorted by charge time."""

    X: FloatArray
    """Point-in-time features: each row only reflects events before its charge."""
    created: FloatArray
    filed: FloatArray
    """When the charge was disputed; ``inf`` if it never was (or not yet)."""
    visa: BoolArray
    fraud: BoolArray
    """The dispute is fraud-coded (so Visa would also receive a fraud report)."""
    observed_until: datetime

    def __post_init__(self) -> None:
        n = len(self.created)
        if any(len(a) != n for a in (self.X, self.filed, self.visa, self.fraud)):
            raise ValueError("every column must have one entry per charge")
        if np.any(np.diff(self.created) < 0):
            raise ValueError("charges must be sorted by time")

    def __len__(self) -> int:
        return len(self.created)

    @classmethod
    def from_dataset(cls, dataset: SyntheticDataset) -> History:
        table = build_features(dataset)
        rows = sorted(table.rows, key=lambda r: r.created_at)
        network = {t.transaction_id: t.network for t in dataset.transactions}
        filed = {
            d.transaction_id: to_days(d.filed_at)
            for d in dataset.disputes
            if d.filed_at <= table.observed_until
        }
        return cls(
            X=np.array([r.values for r in rows], dtype=np.float64).reshape(
                len(rows), len(table.columns)
            ),
            created=np.array([to_days(r.created_at) for r in rows], dtype=np.float64),
            filed=np.array([filed.get(r.transaction_id, np.inf) for r in rows], dtype=np.float64),
            visa=np.array([network[r.transaction_id] is Network.VISA for r in rows], np.bool_),
            fraud=np.array(
                [r.dispute_category is DisputeCategory.FRAUD for r in rows], dtype=np.bool_
            ),
            observed_until=table.observed_until,
        )

    def known_at(self, as_of: datetime) -> History:
        """What the merchant knew just before ``as_of``."""
        now = to_days(as_of)
        n = int(np.searchsorted(self.created, now, side="left"))
        arrived = self.filed[:n] < now
        return History(
            X=self.X[:n],
            created=self.created[:n],
            filed=np.where(arrived, self.filed[:n], np.inf),
            visa=self.visa[:n],
            fraud=self.fraud[:n] & arrived,
            observed_until=min(as_of, self.observed_until),
        )

    def on_network(self, network: Network) -> BoolArray:
        return self.visa if network is Network.VISA else ~self.visa
