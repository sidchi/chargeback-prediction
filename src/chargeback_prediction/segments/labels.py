"""Which segment each charge belongs to.

Segments are *slicing keys for evaluation*, never model inputs, so they are joined from the raw
tables by transaction id instead of being added to the feature matrix. Every key is known at
authorization time (tenure is measured to the charge's own ``created_at``), so a segment that
turns out to be weak is one a merchant could actually route differently.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt

from chargeback_prediction.synthetic import read_dataset
from chargeback_prediction.synthetic.generator import SyntheticDataset


class Dimension(StrEnum):
    NETWORK = "network"
    BIN_COUNTRY = "bin_country"
    PLAN = "plan"
    TENURE = "tenure"

    @property
    def label(self) -> str:
        return _DIMENSION_LABELS[self]


_DIMENSION_LABELS = {
    Dimension.NETWORK: "Network",
    Dimension.BIN_COUNTRY: "BIN country",
    Dimension.PLAN: "Plan",
    Dimension.TENURE: "Account tenure",
}

NO_PLAN = "one_off"
"""Plan value for charges that do not belong to a subscription."""

TENURE_BUCKETS: tuple[tuple[int, str], ...] = (
    (30, "< 30 days"),
    (180, "30-179 days"),
    (365, "180-364 days"),
)
OLDEST_TENURE = "365+ days"


def tenure_bucket(age_days: float) -> str:
    """Bucket an account age; upper bounds are exclusive."""
    if age_days < 0:
        raise ValueError(f"account age must be >= 0 days, got {age_days}")
    for upper, name in TENURE_BUCKETS:
        if age_days < upper:
            return name
    return OLDEST_TENURE


def ordered_values(dimension: Dimension, column: npt.NDArray[np.str_]) -> list[str]:
    """Distinct values in display order: tenure by age, everything else alphabetical."""
    present = {str(v) for v in np.unique(column)}
    if dimension is Dimension.TENURE:
        buckets = [name for _, name in TENURE_BUCKETS] + [OLDEST_TENURE]
        return [b for b in buckets if b in present]
    return sorted(present)


@dataclass(frozen=True, slots=True)
class SegmentLabels:
    """``transaction_id -> value`` for every dimension."""

    by_transaction: Mapping[str, tuple[str, ...]]
    """Values in ``Dimension`` declaration order."""

    def column(self, dimension: Dimension, transaction_ids: Sequence[str]) -> npt.NDArray[np.str_]:
        """Segment value of each id, aligned with ``transaction_ids``.

        Raises:
            ValueError: if any id is unknown. Silently dropping rows would make a report
                about "every segment" describe only the traffic that happened to join.
        """
        missing = [t for t in transaction_ids if t not in self.by_transaction]
        if missing:
            raise ValueError(
                f"{len(missing):,} of {len(transaction_ids):,} charges have no segment labels "
                f"(first: {missing[0]}); is the dataset the one the features were built from?"
            )
        i = list(Dimension).index(dimension)
        return np.array([self.by_transaction[t][i] for t in transaction_ids], dtype=np.str_)

    @classmethod
    def from_dataset(cls, dataset: SyntheticDataset) -> SegmentLabels:
        created = {c.customer_id: c.created_at for c in dataset.customers}
        plans = {s.subscription_id: s.plan.value for s in dataset.subscriptions}
        out: dict[str, tuple[str, ...]] = {}
        for t in dataset.transactions:
            age = (t.created_at - created[t.customer_id]).total_seconds() / 86_400
            out[t.transaction_id] = (
                t.network.value,
                t.bin_country,
                plans[t.subscription_id] if t.subscription_id else NO_PLAN,
                tenure_bucket(age),
            )
        return cls(out)

    @classmethod
    def read(cls, data_dir: Path) -> SegmentLabels:
        return cls.from_dataset(read_dataset(data_dir))
