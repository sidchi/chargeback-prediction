"""Vectorised batch feature pipeline: the same 30 features as :mod:`.pipeline`, in numpy.

:func:`~chargeback_prediction.features.pipeline.build_features` is the reference
implementation: one Python function call per charge, easy to read and to audit. This module
answers the same question for every charge at once. Each history question ("attempts in the
last hour", "approved dollars in the last day", "time of the last card update") becomes a pair
of ``np.searchsorted`` calls over all charges, so the cost is a handful of sorts and binary
searches instead of ~10 Python-level lookups per row.

How a per-customer timeline becomes one sorted array
----------------------------------------------------
Events are keyed ``owner * stride + rank`` where ``rank`` is the event time's index among all
distinct event times. Sorting by that key groups events by owner and orders them in time
within the owner, so *the events of owner o strictly before time t* are exactly the keys
below ``o * stride + (number of distinct event times < t)``. One global ``searchsorted``
answers that for every query, and the owner's first position gives the count. Ranks keep the
keys small (no overflow however long the history) and make the strict ``<`` comparison exact.

The feature *formulas* are the ones in :mod:`~chargeback_prediction.features.vector`; they are
re-expressed here as array arithmetic (same operations in the same order), so the output is
bit-identical to the reference except for ``approved_usd_24h``, which sums integer cents
instead of floating-point dollars (so it is, if anything, the more exact of the two).
``tests/test_vectorized.py`` pins that equivalence on the default dataset and on adversarial
edge cases, and the online parity check (``cbp features --check-online``) works on either
engine's output.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import numpy.typing as npt

from chargeback_prediction.features.pipeline import FeatureRow, FeatureTable
from chargeback_prediction.features.spec import FEATURE_NAMES, HISTORY_CAP_DAYS
from chargeback_prediction.features.vector import (
    CARD_UPDATE_LOOKBACK,
    DAY,
    DECLINE_LOOKBACK,
    HOUR,
    WEEK,
)
from chargeback_prediction.reason_codes import DisputeCategory, Network
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS
from chargeback_prediction.synthetic.generator import SyntheticDataset
from chargeback_prediction.synthetic.schema import (
    CardUpdateSource,
    Plan,
    TransactionKind,
)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_US_PER_SECOND = 1_000_000.0
_SECONDS_PER_DAY = 86_400.0


def _micros(stamps: Sequence[datetime]) -> IntArray:
    """Exact integer microseconds since the epoch (no float rounding of timestamps)."""
    return np.fromiter(((s - _EPOCH) // _MICROSECOND for s in stamps), np.int64, len(stamps))


def _delta_micros(delta: timedelta) -> int:
    return delta // _MICROSECOND


def _days_between(start: IntArray, end: IntArray) -> FloatArray:
    """Vector form of :func:`~chargeback_prediction.features.vector.days_between`."""
    elapsed: FloatArray = (end - start) / _US_PER_SECOND / _SECONDS_PER_DAY
    return np.maximum(0.0, elapsed)


def _days_since(last: IntArray, has_last: BoolArray, at: IntArray) -> FloatArray:
    """Vector form of :func:`~chargeback_prediction.features.vector.days_since`."""
    capped: FloatArray = np.minimum(HISTORY_CAP_DAYS, _days_between(last, at))
    return np.where(has_last, capped, HISTORY_CAP_DAYS)


# ------------------------------------------------------------------------ timelines


class _Events:
    """Events of many owners (customers or subscriptions), answering window queries in bulk.

    ``owner`` is a dense index; events with a negative owner (an id the dataset has no row for)
    are dropped, as the reference pipeline ignores history of unknown customers.
    """

    def __init__(
        self,
        owner: IntArray,
        at: IntArray,
        weight: IntArray | None,
        *,
        n_owners: int,
        distinct_times: IntArray,
    ) -> None:
        keep = owner >= 0
        owner, at = owner[keep], at[keep]
        self._distinct = distinct_times
        self._stride = len(distinct_times) + 1
        key = owner * self._stride + np.searchsorted(distinct_times, at)
        order = np.argsort(key, kind="stable")
        self._keys: IntArray = key[order]
        self._at: IntArray = at[order]
        self._prefix: IntArray | None = None
        if weight is not None:
            self._prefix = np.concatenate(([0], np.cumsum(weight[keep][order], dtype=np.int64)))
        self._first: IntArray = np.searchsorted(
            self._keys, np.arange(n_owners, dtype=np.int64) * self._stride
        )

    def rank(self, at: IntArray) -> IntArray:
        """Number of distinct event times strictly before each ``at`` (a reusable query key)."""
        rank: IntArray = np.searchsorted(self._distinct, at, side="left")
        return rank

    def _position(self, owner: IntArray, rank: IntArray) -> IntArray:
        position: IntArray = np.searchsorted(self._keys, owner * self._stride + rank, side="left")
        return position

    def count(self, owner: IntArray, lo: IntArray, hi: IntArray) -> IntArray:
        """Events of ``owner`` in ``[lo, hi)``; ``lo``/``hi`` are :meth:`rank` keys."""
        return self._position(owner, hi) - self._position(owner, lo)

    def count_before(self, owner: IntArray, rank: IntArray) -> IntArray:
        return self._position(owner, rank) - self._first[owner]

    def total(self, owner: IntArray, lo: IntArray, hi: IntArray) -> IntArray:
        """Sum of event weights of ``owner`` in ``[lo, hi)``."""
        assert self._prefix is not None, "timeline was built without weights"
        return self._prefix[self._position(owner, hi)] - self._prefix[self._position(owner, lo)]

    def last_before(self, owner: IntArray, rank: IntArray) -> tuple[IntArray, BoolArray]:
        """Time of the latest event strictly before the query, and whether there was one."""
        position = self._position(owner, rank)
        has = position > self._first[owner]
        if len(self._at) == 0:
            return np.zeros(len(owner), dtype=np.int64), has
        return self._at[np.maximum(position - 1, 0)], has


def _index_of(ids: Sequence[str], lookup: dict[str, int]) -> IntArray:
    """Dense index per id, ``-1`` for ids not in ``lookup``."""
    return np.fromiter((lookup.get(i, -1) for i in ids), np.int64, len(ids))


def _flags[T](items: Sequence[T], test: Callable[[T], bool]) -> BoolArray:
    return np.fromiter((test(i) for i in items), np.bool_, len(items))


# ------------------------------------------------------------------------- frame


@dataclass(frozen=True, slots=True)
class FeatureFrame:
    """Features and labels as columns: a dense matrix instead of one object per charge.

    Row order matches :class:`~chargeback_prediction.features.pipeline.FeatureTable` (the
    dataset's transaction order), so ``frame.to_table()`` equals ``build_features(dataset)``.
    """

    X: FloatArray
    """``(n_rows, n_features)`` in :data:`~chargeback_prediction.features.spec.FEATURE_NAMES`
    order."""
    transaction_ids: tuple[str, ...]
    customer_ids: tuple[str, ...]
    created_at: tuple[datetime, ...]
    disputed: BoolArray
    reason_codes: tuple[str | None, ...]
    dispute_categories: tuple[DisputeCategory | None, ...]
    label_mature: BoolArray
    observed_until: datetime
    columns: tuple[str, ...] = FEATURE_NAMES

    def __len__(self) -> int:
        return len(self.transaction_ids)

    def to_table(self) -> FeatureTable:
        """The row-oriented :class:`FeatureTable` (what the CSV writer and reports consume)."""
        values = self.X.tolist()
        rows = tuple(
            FeatureRow(
                transaction_id=self.transaction_ids[i],
                customer_id=self.customer_ids[i],
                created_at=self.created_at[i],
                values=tuple(values[i]),
                disputed=bool(self.disputed[i]),
                reason_code=self.reason_codes[i],
                dispute_category=self.dispute_categories[i],
                label_mature=bool(self.label_mature[i]),
            )
            for i in range(len(self))
        )
        return FeatureTable(rows=rows, observed_until=self.observed_until, columns=self.columns)


def _latest_event(dataset: SyntheticDataset) -> datetime:
    stamps = [t.created_at for t in dataset.transactions[-1:]]
    stamps += [d.filed_at for d in dataset.disputes[-1:]]
    stamps += [u.updated_at for u in dataset.card_updates[-1:]]
    if not stamps:
        raise ValueError("dataset has no events; cannot infer observed_until")
    return max(stamps)


def build_feature_frame(
    dataset: SyntheticDataset, *, observed_until: datetime | None = None
) -> FeatureFrame:
    """Vectorised equivalent of :func:`~chargeback_prediction.features.pipeline.build_features`.

    Same arguments, same rows, same feature values (see the module docstring for the one
    float-rounding difference), returned as a :class:`FeatureFrame`.

    Raises:
        ValueError: for an empty dataset or a naive ``observed_until``.
        KeyError: if an approved charge references a customer or subscription with no row.
    """
    cutoff = observed_until or _latest_event(dataset)
    if cutoff.tzinfo is None:
        raise ValueError("observed_until must be timezone-aware")

    txns = dataset.transactions
    customer_index = {c.customer_id: i for i, c in enumerate(dataset.customers)}
    subscription_index = {s.subscription_id: i for i, s in enumerate(dataset.subscriptions)}
    n_customers, n_subscriptions = len(dataset.customers), len(dataset.subscriptions)

    # ---- raw events as arrays
    txn_at = _micros([t.created_at for t in txns])
    txn_customer = _index_of([t.customer_id for t in txns], customer_index)
    txn_subscription = np.fromiter(
        (subscription_index.get(t.subscription_id, -1) if t.subscription_id else -1 for t in txns),
        np.int64,
        len(txns),
    )
    txn_approved = _flags(txns, lambda t: t.approved)
    txn_cents = np.fromiter((t.amount_cents for t in txns), np.int64, len(txns))
    txn_renewal = _flags(txns, lambda t: t.kind is TransactionKind.RENEWAL)

    updates = dataset.card_updates
    update_at = _micros([u.updated_at for u in updates])
    update_customer = _index_of([u.customer_id for u in updates], customer_index)
    update_au = _flags(updates, lambda u: u.source is CardUpdateSource.ACCOUNT_UPDATER)

    disputes = dataset.disputes
    dispute_at = _micros([d.filed_at for d in disputes])  # keyed by filing time, as in .pipeline
    dispute_customer = _index_of([d.customer_id for d in disputes], customer_index)
    dispute_fraud = _flags(disputes, lambda d: d.category is DisputeCategory.FRAUD)

    distinct = np.unique(np.concatenate([txn_at, update_at, dispute_at]))

    def timeline(
        owner: IntArray, at: IntArray, mask: BoolArray, n: int, weight: IntArray | None = None
    ) -> _Events:
        return _Events(
            owner[mask],
            at[mask],
            None if weight is None else weight[mask],
            n_owners=n,
            distinct_times=distinct,
        )

    all_txns = np.ones(len(txns), dtype=np.bool_)
    all_updates = np.ones(len(updates), dtype=np.bool_)
    all_disputes = np.ones(len(disputes), dtype=np.bool_)
    attempts = timeline(txn_customer, txn_at, all_txns, n_customers)
    declines = timeline(txn_customer, txn_at, ~txn_approved, n_customers)
    approved_cents = timeline(txn_customer, txn_at, txn_approved, n_customers, weight=txn_cents)
    au_updates = timeline(update_customer, update_at, update_au, n_customers)
    customer_updates = timeline(update_customer, update_at, ~update_au, n_customers)
    card_updates = timeline(update_customer, update_at, all_updates, n_customers)
    prior_disputes = timeline(dispute_customer, dispute_at, all_disputes, n_customers)
    prior_fraud = timeline(dispute_customer, dispute_at, dispute_fraud, n_customers)
    sub_renewals = timeline(txn_subscription, txn_at, txn_approved & txn_renewal, n_subscriptions)
    sub_declines = timeline(txn_subscription, txn_at, ~txn_approved, n_subscriptions)

    # ---- which charges become rows
    cutoff_us = (cutoff - _EPOCH) // _MICROSECOND
    selected = np.flatnonzero(txn_approved & (txn_at <= cutoff_us))
    rows = [txns[i] for i in selected]
    n = len(rows)
    at = txn_at[selected]
    customer = txn_customer[selected]
    subscription = txn_subscription[selected]
    if (customer < 0).any():
        missing = next(r.customer_id for r, c in zip(rows, customer, strict=True) if c < 0)
        raise KeyError(missing)
    has_subscription = _flags(rows, lambda t: t.subscription_id is not None)
    if (subscription[has_subscription] < 0).any():
        unknown = next(
            r.subscription_id
            for r, s, h in zip(rows, subscription, has_subscription, strict=True)
            if h and s < 0
        )
        raise KeyError(unknown)

    # ---- per-customer and per-subscription attributes, gathered per row
    customers = dataset.customers
    c_created = _micros([c.created_at for c in customers])[customer]
    c_disposable = _flags(customers, lambda c: c.email_domain_type == "disposable")[customer]
    c_freemail = _flags(customers, lambda c: c.email_domain_type == "freemail")[customer]
    c_billing_mismatch = _flags(customers, lambda c: c.country != c.bin_country)[customer]

    subs = dataset.subscriptions
    s = np.maximum(subscription, 0)  # rows without a subscription are masked out below

    def per_subscription(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
        return values[s] if len(values) else np.zeros(n, dtype=values.dtype)

    s_annual: BoolArray = per_subscription(_flags(subs, lambda x: x.plan is Plan.ANNUAL))  # type: ignore[assignment]
    s_started: IntArray = per_subscription(_micros([x.started_at for x in subs]))  # type: ignore[assignment]
    s_has_cancel: BoolArray = per_subscription(  # type: ignore[assignment]
        _flags(subs, lambda x: x.cancel_requested_at is not None)
    )
    s_cancel_at: IntArray = per_subscription(  # type: ignore[assignment]
        np.fromiter(
            (
                (x.cancel_requested_at - _EPOCH) // _MICROSECOND if x.cancel_requested_at else 0
                for x in subs
            ),
            np.int64,
            len(subs),
        )
    )

    # ---- queries
    r_t = attempts.rank(at)
    r_hour, r_day, r_week = (attempts.rank(at - _delta_micros(w)) for w in (HOUR, DAY, WEEK))
    r_decl30 = attempts.rank(at - _delta_micros(DECLINE_LOOKBACK))
    r_upd90 = attempts.rank(at - _delta_micros(CARD_UPDATE_LOOKBACK))
    # All timelines share one set of distinct times, so a rank is valid for every timeline.
    last_attempt, has_attempt = attempts.last_before(customer, r_t)
    last_update, has_update = card_updates.last_before(customer, r_t)
    last_dispute, has_dispute = prior_disputes.last_before(customer, r_t)
    cents_24h = approved_cents.total(customer, r_day, r_t)
    sub_idx = np.where(has_subscription, subscription, 0)
    if n_subscriptions:
        sub_renewal_count = np.where(has_subscription, sub_renewals.count_before(sub_idx, r_t), 0)
        sub_decline_count = np.where(has_subscription, sub_declines.count_before(sub_idx, r_t), 0)
    else:
        sub_renewal_count = sub_decline_count = np.zeros(n, dtype=np.int64)

    ip_missing = _flags(rows, lambda t: t.ip_country is None)
    ip_mismatch = _flags(rows, lambda t: t.ip_country is not None and t.ip_country != t.bin_country)
    kinds = [t.kind for t in rows]

    def kind_is(kind: TransactionKind) -> FloatArray:
        return np.fromiter((k is kind for k in kinds), np.float64, n)

    def f(a: npt.NDArray[np.generic]) -> FloatArray:
        return a.astype(np.float64)

    columns: dict[str, FloatArray] = {
        "amount_usd": np.fromiter((t.amount_cents / 100 for t in rows), np.float64, n),
        "is_initial": kind_is(TransactionKind.INITIAL),
        "is_renewal": kind_is(TransactionKind.RENEWAL),
        "is_one_off": kind_is(TransactionKind.ONE_OFF),
        "is_mastercard": f(_flags(rows, lambda t: t.network is Network.MASTERCARD)),
        "attempt": np.fromiter((t.attempt for t in rows), np.float64, n),
        "account_age_days": _days_between(c_created, at),
        "email_disposable": f(c_disposable),
        "email_freemail": f(c_freemail),
        "ip_missing": f(ip_missing),
        "ip_bin_mismatch": f(ip_mismatch),
        "billing_bin_mismatch": f(c_billing_mismatch),
        "attempts_1h": f(attempts.count(customer, r_hour, r_t)),
        "attempts_24h": f(attempts.count(customer, r_day, r_t)),
        "attempts_7d": f(attempts.count(customer, r_week, r_t)),
        "declines_24h": f(declines.count(customer, r_day, r_t)),
        "declines_30d": f(declines.count(customer, r_decl30, r_t)),
        "approved_usd_24h": cents_24h / 100,
        "days_since_prev_attempt": _days_since(last_attempt, has_attempt, at),
        "au_updates_90d": f(au_updates.count(customer, r_upd90, r_t)),
        "customer_card_updates_90d": f(customer_updates.count(customer, r_upd90, r_t)),
        "days_since_card_update": _days_since(last_update, has_update, at),
        "plan_is_annual": f(has_subscription & s_annual),
        "subscription_age_days": np.where(has_subscription, _days_between(s_started, at), 0.0),
        "prior_approved_renewals": f(sub_renewal_count),
        "prior_subscription_declines": f(sub_decline_count),
        "charged_after_cancel_request": f(has_subscription & s_has_cancel & (s_cancel_at < at)),
        "prior_disputes": f(prior_disputes.count_before(customer, r_t)),
        "prior_fraud_disputes": f(prior_fraud.count_before(customer, r_t)),
        "days_since_last_dispute": _days_since(last_dispute, has_dispute, at),
    }
    X: FloatArray = np.column_stack([columns[name] for name in FEATURE_NAMES]).reshape(
        n, len(FEATURE_NAMES)
    )

    # ---- labels
    dispute_by_txn = {d.transaction_id: d for d in disputes if d.filed_at <= cutoff}
    matches = [dispute_by_txn.get(t.transaction_id) for t in rows]
    window_us = _delta_micros(timedelta(days=MAX_DISPUTE_WINDOW_DAYS))
    return FeatureFrame(
        X=X,
        transaction_ids=tuple(t.transaction_id for t in rows),
        customer_ids=tuple(t.customer_id for t in rows),
        created_at=tuple(t.created_at for t in rows),
        disputed=_flags(matches, lambda d: d is not None),
        reason_codes=tuple(d.reason_code if d else None for d in matches),
        dispute_categories=tuple(d.category if d else None for d in matches),
        label_mature=at + window_us <= cutoff_us,
        observed_until=cutoff,
    )


def build_features_vectorized(
    dataset: SyntheticDataset, *, observed_until: datetime | None = None
) -> FeatureTable:
    """:func:`build_feature_frame` as a :class:`FeatureTable`: a drop-in for ``build_features``."""
    return build_feature_frame(dataset, observed_until=observed_until).to_table()
