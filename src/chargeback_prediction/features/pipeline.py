"""Point-in-time feature pipeline: raw events in, one feature row per approved charge out.

The pipeline indexes each customer's and subscription's events into sorted timelines with
prefix sums, so every windowed count or sum is two binary searches. This is the **reference
implementation**: one readable function call per charge (about 1.3 s for the default ~40k
attempts). :func:`~chargeback_prediction.features.build_feature_frame` computes the same matrix
with numpy, about 5-7x faster, and is tested against this module; ``cbp features`` uses it by
default. Either would work on a production export because they only read the raw tables.

Look-ahead is prevented structurally: every query asks for events in ``[t - window, t)``, so
events at or after the charge's own timestamp are never visible to it.

The feature formulas themselves live in :mod:`~chargeback_prediction.features.vector`, shared
with the online engine that computes the same vector at serving time.
"""

from __future__ import annotations

import csv
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import accumulate
from pathlib import Path

from chargeback_prediction.features.spec import FEATURE_NAMES
from chargeback_prediction.features.vector import (
    CARD_UPDATE_LOOKBACK,
    DAY,
    DECLINE_LOOKBACK,
    HOUR,
    WEEK,
    HistorySnapshot,
    SubscriptionSnapshot,
    feature_vector,
)
from chargeback_prediction.reason_codes import DisputeCategory
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS
from chargeback_prediction.synthetic.generator import SyntheticDataset
from chargeback_prediction.synthetic.schema import (
    CardUpdateSource,
    Customer,
    Dispute,
    Subscription,
    Transaction,
    TransactionKind,
)

LABEL_COLUMNS: tuple[str, ...] = ("disputed", "reason_code", "dispute_category", "label_mature")
ID_COLUMNS: tuple[str, ...] = ("transaction_id", "customer_id", "created_at")


@dataclass(frozen=True, slots=True)
class FeatureRow:
    """Features and labels for one approved transaction."""

    transaction_id: str
    customer_id: str
    created_at: datetime
    values: tuple[float, ...]
    """Feature values in :data:`~chargeback_prediction.features.spec.FEATURE_NAMES` order."""
    disputed: bool
    """Label: a dispute on this transaction was filed within the observed window."""
    reason_code: str | None
    dispute_category: DisputeCategory | None
    label_mature: bool
    """The full dispute window has elapsed, so ``disputed=False`` is a confirmed negative."""

    def feature(self, name: str) -> float:
        return self.values[FEATURE_NAMES.index(name)]


@dataclass(frozen=True, slots=True)
class FeatureTable:
    rows: tuple[FeatureRow, ...]
    observed_until: datetime
    """Labels reflect disputes filed up to this instant."""

    columns: tuple[str, ...] = FEATURE_NAMES

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[FeatureRow]:
        return iter(self.rows)

    def column(self, name: str) -> list[float]:
        idx = self.columns.index(name)
        return [row.values[idx] for row in self.rows]

    def write_csv(self, path: Path) -> None:
        """Write ids, features and labels to one CSV (labels last, so they are easy to drop)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow((*ID_COLUMNS, *self.columns, *LABEL_COLUMNS))
            for row in self.rows:
                writer.writerow(
                    (
                        row.transaction_id,
                        row.customer_id,
                        row.created_at.isoformat(),
                        *(_fmt(v) for v in row.values),
                        "true" if row.disputed else "false",
                        row.reason_code or "",
                        row.dispute_category or "",
                        "true" if row.label_mature else "false",
                    )
                )


def _fmt(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.6g}"


# --------------------------------------------------------------------- timelines


class _Timeline:
    """Sorted event times with prefix sums, answering "how many / how much in [lo, hi)"."""

    __slots__ = ("_prefix", "_times")

    def __init__(self, events: Sequence[tuple[datetime, float]]) -> None:
        ordered = sorted(events, key=lambda e: e[0])
        self._times = [t for t, _ in ordered]
        self._prefix = [0.0, *accumulate(w for _, w in ordered)]

    def _index(self, at: datetime) -> int:
        return bisect_left(self._times, at)

    def count(self, lo: datetime, hi: datetime) -> int:
        return max(0, self._index(hi) - self._index(lo))

    def total(self, lo: datetime, hi: datetime) -> float:
        i, j = self._index(lo), self._index(hi)
        return self._prefix[j] - self._prefix[i] if j > i else 0.0

    def count_before(self, at: datetime) -> int:
        return self._index(at)

    def last_before(self, at: datetime) -> datetime | None:
        i = self._index(at)
        return self._times[i - 1] if i else None


_EMPTY = _Timeline(())


@dataclass(frozen=True, slots=True)
class _CustomerHistory:
    attempts: _Timeline
    declines: _Timeline
    approved_usd: _Timeline
    au_updates: _Timeline
    customer_updates: _Timeline
    card_updates: _Timeline
    disputes: _Timeline
    fraud_disputes: _Timeline


@dataclass(frozen=True, slots=True)
class _SubscriptionHistory:
    subscription: Subscription
    approved_renewals: _Timeline
    declines: _Timeline


def _index_customers(ds: SyntheticDataset) -> dict[str, _CustomerHistory]:
    txns: dict[str, list[Transaction]] = defaultdict(list)
    for t in ds.transactions:
        txns[t.customer_id].append(t)
    updates: dict[str, list[tuple[datetime, CardUpdateSource]]] = defaultdict(list)
    for u in ds.card_updates:
        updates[u.customer_id].append((u.updated_at, u.source))
    disputes: dict[str, list[Dispute]] = defaultdict(list)
    for d in ds.disputes:
        disputes[d.customer_id].append(d)

    out: dict[str, _CustomerHistory] = {}
    for c in ds.customers:
        ts = txns.get(c.customer_id, [])
        ups = updates.get(c.customer_id, [])
        dps = disputes.get(c.customer_id, [])
        out[c.customer_id] = _CustomerHistory(
            attempts=_Timeline([(t.created_at, 1.0) for t in ts]),
            declines=_Timeline([(t.created_at, 1.0) for t in ts if not t.approved]),
            approved_usd=_Timeline(
                [(t.created_at, t.amount_cents / 100) for t in ts if t.approved]
            ),
            au_updates=_Timeline(
                [(at, 1.0) for at, src in ups if src is CardUpdateSource.ACCOUNT_UPDATER]
            ),
            customer_updates=_Timeline(
                [(at, 1.0) for at, src in ups if src is CardUpdateSource.CUSTOMER]
            ),
            card_updates=_Timeline([(at, 1.0) for at, _ in ups]),
            # Keyed by filing time: that is when the merchant learns about a dispute.
            disputes=_Timeline([(d.filed_at, 1.0) for d in dps]),
            fraud_disputes=_Timeline(
                [(d.filed_at, 1.0) for d in dps if d.category is DisputeCategory.FRAUD]
            ),
        )
    return out


def _index_subscriptions(ds: SyntheticDataset) -> dict[str, _SubscriptionHistory]:
    txns: dict[str, list[Transaction]] = defaultdict(list)
    for t in ds.transactions:
        if t.subscription_id is not None:
            txns[t.subscription_id].append(t)
    return {
        s.subscription_id: _SubscriptionHistory(
            subscription=s,
            approved_renewals=_Timeline(
                [
                    (t.created_at, 1.0)
                    for t in txns.get(s.subscription_id, [])
                    if t.approved and t.kind is TransactionKind.RENEWAL
                ]
            ),
            declines=_Timeline(
                [(t.created_at, 1.0) for t in txns.get(s.subscription_id, []) if not t.approved]
            ),
        )
        for s in ds.subscriptions
    }


# ---------------------------------------------------------------------- features


def _feature_values(
    txn: Transaction,
    customer: Customer,
    hist: _CustomerHistory,
    sub: _SubscriptionHistory | None,
) -> tuple[float, ...]:
    t = txn.created_at
    history = HistorySnapshot(
        attempts_1h=hist.attempts.count(t - HOUR, t),
        attempts_24h=hist.attempts.count(t - DAY, t),
        attempts_7d=hist.attempts.count(t - WEEK, t),
        declines_24h=hist.declines.count(t - DAY, t),
        declines_30d=hist.declines.count(t - DECLINE_LOOKBACK, t),
        approved_usd_24h=hist.approved_usd.total(t - DAY, t),
        last_attempt_at=hist.attempts.last_before(t),
        au_updates_90d=hist.au_updates.count(t - CARD_UPDATE_LOOKBACK, t),
        customer_card_updates_90d=hist.customer_updates.count(t - CARD_UPDATE_LOOKBACK, t),
        last_card_update_at=hist.card_updates.last_before(t),
        prior_disputes=hist.disputes.count_before(t),
        prior_fraud_disputes=hist.fraud_disputes.count_before(t),
        last_dispute_at=hist.disputes.last_before(t),
    )
    subscription = None
    if sub is not None:
        s = sub.subscription
        subscription = SubscriptionSnapshot(
            plan=s.plan,
            started_at=s.started_at,
            cancel_requested_at=s.cancel_requested_at,
            prior_approved_renewals=sub.approved_renewals.count_before(t),
            prior_declines=sub.declines.count_before(t),
        )
    return feature_vector(txn, customer, history, subscription)


def _latest_event(ds: SyntheticDataset) -> datetime:
    stamps = [t.created_at for t in ds.transactions[-1:]]
    stamps += [d.filed_at for d in ds.disputes[-1:]]
    stamps += [u.updated_at for u in ds.card_updates[-1:]]
    if not stamps:
        raise ValueError("dataset has no events; cannot infer observed_until")
    return max(stamps)


def build_features(
    dataset: SyntheticDataset, *, observed_until: datetime | None = None
) -> FeatureTable:
    """Build one point-in-time feature row per approved transaction.

    Args:
        dataset: Raw tables. Each table must be sorted by time, as produced by
            :func:`~chargeback_prediction.synthetic.generate` and
            :func:`~chargeback_prediction.synthetic.read_dataset`.
        observed_until: When the data snapshot was taken. Disputes filed later are ignored
            and labels younger than the dispute window are marked immature. Defaults to the
            latest event in the dataset.
    """
    cutoff = observed_until or _latest_event(dataset)
    if cutoff.tzinfo is None:
        raise ValueError("observed_until must be timezone-aware")
    customers = {c.customer_id: c for c in dataset.customers}
    histories = _index_customers(dataset)
    subscriptions = _index_subscriptions(dataset)
    dispute_by_txn = {d.transaction_id: d for d in dataset.disputes if d.filed_at <= cutoff}
    window = timedelta(days=MAX_DISPUTE_WINDOW_DAYS)

    rows: list[FeatureRow] = []
    for txn in dataset.transactions:
        if not txn.approved or txn.created_at > cutoff:
            continue
        sub = subscriptions[txn.subscription_id] if txn.subscription_id else None
        dispute = dispute_by_txn.get(txn.transaction_id)
        rows.append(
            FeatureRow(
                transaction_id=txn.transaction_id,
                customer_id=txn.customer_id,
                created_at=txn.created_at,
                values=_feature_values(
                    txn, customers[txn.customer_id], histories[txn.customer_id], sub
                ),
                disputed=dispute is not None,
                reason_code=dispute.reason_code if dispute else None,
                dispute_category=dispute.category if dispute else None,
                label_mature=txn.created_at + window <= cutoff,
            )
        )
    return FeatureTable(rows=tuple(rows), observed_until=cutoff)
