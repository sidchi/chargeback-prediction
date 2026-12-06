"""Online feature computation: incremental per-customer state, one authorization at a time.

The batch pipeline sees the whole dataset and answers history questions with binary searches
over sorted timelines. At authorization time there is no dataset, only a stream of events
(sign-ups, attempts and their outcomes, card updates, disputes) and one charge to score
*now*. :class:`OnlineFeatureStore` keeps just enough state per customer to answer the same
questions:

* **Sliding windows** (attempts in the last 1h/24h/7d, declines in 24h/30d, approved dollars
  in 24h, card updates in 90d) are deques of ``(time, weight)``. Each new event evicts entries
  older than the window's horizon, so state per customer is bounded by its activity in the
  longest window (90 days of card updates, 30 days of declines), not by its lifetime.
* **Lifetime counters** (prior disputes, approved renewals, subscription declines) and
  **"days since"** features are O(1): a running total plus the latest timestamp.

Both engines feed the same :func:`~chargeback_prediction.features.vector.feature_vector`, so
the only thing that can disagree is this bookkeeping; :func:`check_parity` replays a dataset
through the store and compares every approved charge with the batch row.

Point-in-time semantics match the batch pipeline exactly: a charge at ``t`` sees events in
``[t - window, t)``. Events at the same instant as the charge are recorded but not counted,
which is why every counter remembers how many events share its latest timestamp.

Ordering contract: events for a customer must arrive in non-decreasing time, and a charge is
scored no earlier than the customer's latest event. A late event is rejected with
:class:`OutOfOrderEventError` rather than silently corrupting a window. A production stream
processor would hold a watermark with allowed lateness (or key the state by event time in a
store such as Flink's RocksDB backend); this in-memory store is the reference implementation
those would be tested against.

The store is thread-safe: every public method holds one lock, because FastAPI runs sync
endpoints on a thread pool and deques may not be mutated while another thread iterates them.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import ClassVar

from chargeback_prediction.features.pipeline import FeatureTable, build_features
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
from chargeback_prediction.reason_codes import DisputeCategory, Network
from chargeback_prediction.synthetic.generator import SyntheticDataset
from chargeback_prediction.synthetic.schema import (
    CardUpdateSource,
    Customer,
    Plan,
    Transaction,
    TransactionKind,
)

# ----------------------------------------------------------------------- errors


class OnlineFeatureError(Exception):
    """Base class for events or authorizations the store cannot accept."""


class UnknownEntityError(OnlineFeatureError, LookupError):
    """The customer or subscription has not been registered."""


class DuplicateEntityError(OnlineFeatureError):
    """The customer or subscription is already registered."""


class OutOfOrderEventError(OnlineFeatureError):
    """An event or authorization is older than the customer's latest event."""


# ------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class CustomerRecord:
    """The static account attributes the features read.

    Deliberately narrower than :class:`~chargeback_prediction.synthetic.schema.Customer`: the
    synthetic ``persona`` is a ground-truth label and must never reach serving.
    """

    customer_id: str
    created_at: datetime
    country: str
    email_domain_type: str
    bin_country: str

    @classmethod
    def from_customer(cls, customer: Customer) -> CustomerRecord:
        return cls(
            customer_id=customer.customer_id,
            created_at=customer.created_at,
            country=customer.country,
            email_domain_type=customer.email_domain_type,
            bin_country=customer.bin_country,
        )


@dataclass(frozen=True, slots=True)
class Authorization:
    """A charge about to be authorized: a transaction without an outcome yet."""

    transaction_id: str
    customer_id: str
    subscription_id: str | None
    created_at: datetime
    kind: TransactionKind
    amount_cents: int
    network: Network
    bin_country: str
    ip_country: str | None
    attempt: int = 1
    currency: str = "USD"

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        if self.amount_cents < 0:
            raise ValueError("amount_cents must be non-negative")
        if self.attempt < 1:
            raise ValueError("attempt must be >= 1")
        if (self.kind is TransactionKind.ONE_OFF) != (self.subscription_id is None):
            raise ValueError(
                "subscription_id is required for initial and renewal charges and must be "
                "absent for one-off purchases"
            )

    @classmethod
    def from_transaction(cls, txn: Transaction) -> Authorization:
        return cls(
            transaction_id=txn.transaction_id,
            customer_id=txn.customer_id,
            subscription_id=txn.subscription_id,
            created_at=txn.created_at,
            kind=txn.kind,
            amount_cents=txn.amount_cents,
            network=txn.network,
            bin_country=txn.bin_country,
            ip_country=txn.ip_country,
            attempt=txn.attempt,
            currency=txn.currency,
        )


# ------------------------------------------------------------- state primitives


class _Window:
    """Events within ``horizon`` of the newest one, answering counts and sums over ``[lo, hi)``.

    Eviction happens on :meth:`add`, relative to the event being added. Queries never evict, so
    they are read-only; they are only asked at or after the newest event, so nothing a query
    needs (``lo >= newest - horizon``) has been evicted.
    """

    __slots__ = ("_events", "_horizon")

    def __init__(self, horizon: timedelta) -> None:
        self._horizon = horizon
        self._events: deque[tuple[datetime, int]] = deque()

    def __len__(self) -> int:
        return len(self._events)

    def add(self, at: datetime, weight: int = 1) -> None:
        self._events.append((at, weight))
        oldest = at - self._horizon
        while self._events[0][0] < oldest:
            self._events.popleft()

    def _check(self, window: timedelta) -> None:
        if window > self._horizon:
            raise ValueError(f"window {window} exceeds horizon {self._horizon}")

    def count(self, at: datetime, window: timedelta) -> int:
        self._check(window)
        lo = at - window
        return sum(1 for t, _ in self._events if lo <= t < at)

    def total(self, at: datetime, window: timedelta) -> int:
        self._check(window)
        lo = at - window
        return sum(w for t, w in self._events if lo <= t < at)


class _Tally:
    """A lifetime count plus "latest event strictly before t", in O(1) state.

    To exclude events at exactly ``t`` it remembers how many events share the latest timestamp
    and the distinct timestamp before it.
    """

    __slots__ = ("_at_latest", "_latest", "_previous", "_total")

    def __init__(self) -> None:
        self._total = 0
        self._latest: datetime | None = None
        self._at_latest = 0
        self._previous: datetime | None = None

    def add(self, at: datetime) -> None:
        if self._latest is None or at > self._latest:
            self._previous, self._latest, self._at_latest = self._latest, at, 1
        else:
            self._at_latest += 1
        self._total += 1

    def count_before(self, at: datetime) -> int:
        return self._total - self._at_latest if at == self._latest else self._total

    def last_before(self, at: datetime) -> datetime | None:
        return self._previous if at == self._latest else self._latest


@dataclass(slots=True)
class _CustomerState:
    profile: CustomerRecord
    watermark: datetime
    """Time of the customer's latest event; nothing older is accepted."""
    attempts: _Window = field(default_factory=lambda: _Window(WEEK))
    attempt_tally: _Tally = field(default_factory=_Tally)
    declines: _Window = field(default_factory=lambda: _Window(DECLINE_LOOKBACK))
    approved_cents: _Window = field(default_factory=lambda: _Window(DAY))
    au_updates: _Window = field(default_factory=lambda: _Window(CARD_UPDATE_LOOKBACK))
    customer_updates: _Window = field(default_factory=lambda: _Window(CARD_UPDATE_LOOKBACK))
    card_updates: _Tally = field(default_factory=_Tally)
    disputes: _Tally = field(default_factory=_Tally)
    fraud_disputes: _Tally = field(default_factory=_Tally)

    def buffered(self) -> int:
        return sum(
            len(w)
            for w in (
                self.attempts,
                self.declines,
                self.approved_cents,
                self.au_updates,
                self.customer_updates,
            )
        )

    def snapshot(self, at: datetime) -> HistorySnapshot:
        return HistorySnapshot(
            attempts_1h=self.attempts.count(at, HOUR),
            attempts_24h=self.attempts.count(at, DAY),
            attempts_7d=self.attempts.count(at, WEEK),
            declines_24h=self.declines.count(at, DAY),
            declines_30d=self.declines.count(at, DECLINE_LOOKBACK),
            approved_usd_24h=self.approved_cents.total(at, DAY) / 100,
            last_attempt_at=self.attempt_tally.last_before(at),
            au_updates_90d=self.au_updates.count(at, CARD_UPDATE_LOOKBACK),
            customer_card_updates_90d=self.customer_updates.count(at, CARD_UPDATE_LOOKBACK),
            last_card_update_at=self.card_updates.last_before(at),
            prior_disputes=self.disputes.count_before(at),
            prior_fraud_disputes=self.fraud_disputes.count_before(at),
            last_dispute_at=self.disputes.last_before(at),
        )


@dataclass(slots=True)
class _SubscriptionState:
    customer_id: str
    plan: Plan
    started_at: datetime
    cancel_requested_at: datetime | None = None
    renewals: _Tally = field(default_factory=_Tally)
    declines: _Tally = field(default_factory=_Tally)

    def snapshot(self, at: datetime) -> SubscriptionSnapshot:
        return SubscriptionSnapshot(
            plan=self.plan,
            started_at=self.started_at,
            cancel_requested_at=self.cancel_requested_at,
            prior_approved_renewals=self.renewals.count_before(at),
            prior_declines=self.declines.count_before(at),
        )


# ------------------------------------------------------------------------ store


@dataclass(frozen=True, slots=True)
class StoreStats:
    customers: int
    subscriptions: int
    events: int
    """Events applied since the store was created."""
    buffered_window_entries: int
    """Entries held across all sliding windows: the store's memory driver."""
    latest_event_at: datetime | None


class OnlineFeatureStore:
    """Incremental feature state for every customer, updated one event at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._customers: dict[str, _CustomerState] = {}
        self._subscriptions: dict[str, _SubscriptionState] = {}
        self._events = 0
        self._latest: datetime | None = None

    @classmethod
    def from_dataset(
        cls, dataset: SyntheticDataset, *, until: datetime | None = None
    ) -> OnlineFeatureStore:
        """Replay a dataset's events (those at or before ``until``, if given) into a new store."""
        store = cls()
        for event in replay(dataset):
            if until is not None and event.at > until:
                break
            event.apply(store)
        return store

    # --- events

    def _customer(self, customer_id: str) -> _CustomerState:
        try:
            return self._customers[customer_id]
        except KeyError:
            raise UnknownEntityError(f"unknown customer {customer_id!r}") from None

    def _subscription(self, subscription_id: str) -> _SubscriptionState:
        try:
            return self._subscriptions[subscription_id]
        except KeyError:
            raise UnknownEntityError(f"unknown subscription {subscription_id!r}") from None

    def _advance(self, state: _CustomerState, at: datetime, what: str) -> None:
        if at.tzinfo is None:
            raise ValueError(f"{what} time must be timezone-aware")
        if at < state.watermark:
            raise OutOfOrderEventError(
                f"{what} at {at.isoformat()} is older than customer "
                f"{state.profile.customer_id!r}'s latest event at {state.watermark.isoformat()}"
            )
        state.watermark = at
        self._events += 1
        if self._latest is None or at > self._latest:
            self._latest = at

    def register_customer(self, customer: CustomerRecord) -> None:
        """Start tracking a customer from account creation."""
        with self._lock:
            if customer.customer_id in self._customers:
                raise DuplicateEntityError(f"customer {customer.customer_id!r} already exists")
            state = _CustomerState(profile=customer, watermark=customer.created_at)
            self._customers[customer.customer_id] = state
            self._advance(state, customer.created_at, "sign-up")

    def start_subscription(
        self, subscription_id: str, customer_id: str, plan: Plan, started_at: datetime
    ) -> None:
        with self._lock:
            state = self._customer(customer_id)
            if subscription_id in self._subscriptions:
                raise DuplicateEntityError(f"subscription {subscription_id!r} already exists")
            self._advance(state, started_at, "subscription start")
            self._subscriptions[subscription_id] = _SubscriptionState(
                customer_id=customer_id, plan=plan, started_at=started_at
            )

    def request_cancel(self, subscription_id: str, at: datetime) -> None:
        """The customer asked to cancel; later charges on it are 'charged after cancel'."""
        with self._lock:
            sub = self._subscription(subscription_id)
            self._advance(self._customers[sub.customer_id], at, "cancel request")
            if sub.cancel_requested_at is None:
                sub.cancel_requested_at = at

    def record_attempt(self, authorization: Authorization, *, approved: bool) -> None:
        """An authorization attempt and its outcome (declines count toward velocity too)."""
        with self._lock:
            state, sub = self._resolve(authorization)
            at = authorization.created_at
            self._advance(state, at, "attempt")
            state.attempts.add(at)
            state.attempt_tally.add(at)
            if approved:
                state.approved_cents.add(at, authorization.amount_cents)
            else:
                state.declines.add(at)
            if sub is not None:
                if not approved:
                    sub.declines.add(at)
                elif authorization.kind is TransactionKind.RENEWAL:
                    sub.renewals.add(at)

    def record_card_update(self, customer_id: str, at: datetime, source: CardUpdateSource) -> None:
        with self._lock:
            state = self._customer(customer_id)
            self._advance(state, at, "card update")
            state.card_updates.add(at)
            if source is CardUpdateSource.ACCOUNT_UPDATER:
                state.au_updates.add(at)
            else:
                state.customer_updates.add(at)

    def record_dispute(
        self, customer_id: str, filed_at: datetime, category: DisputeCategory
    ) -> None:
        """A dispute the customer filed, keyed by filing time (when the merchant learns of it)."""
        with self._lock:
            state = self._customer(customer_id)
            self._advance(state, filed_at, "dispute")
            state.disputes.add(filed_at)
            if category is DisputeCategory.FRAUD:
                state.fraud_disputes.add(filed_at)

    # --- queries

    def _resolve(
        self, authorization: Authorization
    ) -> tuple[_CustomerState, _SubscriptionState | None]:
        state = self._customer(authorization.customer_id)
        if authorization.subscription_id is None:
            return state, None
        sub = self._subscription(authorization.subscription_id)
        if sub.customer_id != authorization.customer_id:
            raise UnknownEntityError(
                f"subscription {authorization.subscription_id!r} does not belong to customer "
                f"{authorization.customer_id!r}"
            )
        return state, sub

    def features(self, authorization: Authorization) -> tuple[float, ...]:
        """The feature vector for an authorization, without recording it.

        Raises:
            UnknownEntityError: for an unregistered customer or subscription.
            OutOfOrderEventError: if the authorization is older than the customer's latest
                event (its windows may already have moved past it).
        """
        with self._lock:
            state, sub = self._resolve(authorization)
            at = authorization.created_at
            if at < state.watermark:
                raise OutOfOrderEventError(
                    f"authorization at {at.isoformat()} is older than customer "
                    f"{authorization.customer_id!r}'s latest event at "
                    f"{state.watermark.isoformat()}"
                )
            return feature_vector(
                authorization,
                state.profile,
                state.snapshot(at),
                sub.snapshot(at) if sub is not None else None,
            )

    def stats(self) -> StoreStats:
        with self._lock:
            return StoreStats(
                customers=len(self._customers),
                subscriptions=len(self._subscriptions),
                events=self._events,
                buffered_window_entries=sum(s.buffered() for s in self._customers.values()),
                latest_event_at=self._latest,
            )


# ----------------------------------------------------------------------- replay


@dataclass(frozen=True, slots=True)
class _Event:
    at: datetime
    priority: ClassVar[int] = 2
    """Tie-break at equal timestamps: an entity must exist before anything happens to it."""

    def apply(self, store: OnlineFeatureStore) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class CustomerCreated(_Event):
    customer: CustomerRecord
    priority: ClassVar[int] = 0

    def apply(self, store: OnlineFeatureStore) -> None:
        store.register_customer(self.customer)


@dataclass(frozen=True, slots=True)
class SubscriptionStarted(_Event):
    subscription_id: str
    customer_id: str
    plan: Plan
    priority: ClassVar[int] = 1

    def apply(self, store: OnlineFeatureStore) -> None:
        store.start_subscription(self.subscription_id, self.customer_id, self.plan, self.at)


@dataclass(frozen=True, slots=True)
class CancelRequested(_Event):
    subscription_id: str

    def apply(self, store: OnlineFeatureStore) -> None:
        store.request_cancel(self.subscription_id, self.at)


@dataclass(frozen=True, slots=True)
class AttemptRecorded(_Event):
    authorization: Authorization
    approved: bool

    def apply(self, store: OnlineFeatureStore) -> None:
        store.record_attempt(self.authorization, approved=self.approved)


@dataclass(frozen=True, slots=True)
class CardUpdated(_Event):
    customer_id: str
    source: CardUpdateSource

    def apply(self, store: OnlineFeatureStore) -> None:
        store.record_card_update(self.customer_id, self.at, self.source)


@dataclass(frozen=True, slots=True)
class DisputeFiled(_Event):
    customer_id: str
    category: DisputeCategory

    def apply(self, store: OnlineFeatureStore) -> None:
        store.record_dispute(self.customer_id, self.at, self.category)


Event = (
    CustomerCreated
    | SubscriptionStarted
    | CancelRequested
    | AttemptRecorded
    | CardUpdated
    | DisputeFiled
)


def _events(dataset: SyntheticDataset) -> Iterator[Event]:
    for c in dataset.customers:
        yield CustomerCreated(c.created_at, CustomerRecord.from_customer(c))
    for s in dataset.subscriptions:
        yield SubscriptionStarted(s.started_at, s.subscription_id, s.customer_id, s.plan)
        if s.cancel_requested_at is not None:
            yield CancelRequested(s.cancel_requested_at, s.subscription_id)
    for t in dataset.transactions:
        yield AttemptRecorded(t.created_at, Authorization.from_transaction(t), t.approved)
    for u in dataset.card_updates:
        yield CardUpdated(u.updated_at, u.customer_id, u.source)
    for d in dataset.disputes:
        yield DisputeFiled(d.filed_at, d.customer_id, d.category)


def replay(dataset: SyntheticDataset) -> list[Event]:
    """Every raw record in the dataset as one event stream, in the order it would have arrived.

    Sorted by time, then entity creation before activity. The sort is stable, so attempts that
    share a timestamp keep their order in the transactions table.
    """
    return sorted(_events(dataset), key=lambda e: (e.at, e.priority))


# ----------------------------------------------------------------------- parity


@dataclass(frozen=True, slots=True)
class Mismatch:
    transaction_id: str
    feature: str
    batch: float
    online: float


@dataclass(frozen=True, slots=True)
class ParityReport:
    """Batch vs. online features for every approved charge in a dataset."""

    rows: int
    max_abs_diff: dict[str, float]
    mismatches: tuple[Mismatch, ...]
    """Values that differ beyond tolerance (capped; see ``mismatch_count``)."""
    mismatch_count: int
    missing: tuple[str, ...]
    """Batch rows the replay never produced (should always be empty)."""

    @property
    def ok(self) -> bool:
        return self.mismatch_count == 0 and not self.missing

    def render(self) -> str:
        lines = [
            f"rows compared   {self.rows:>8}  ({len(self.max_abs_diff)} features each)",
            f"mismatches      {self.mismatch_count:>8}",
            f"missing rows    {len(self.missing):>8}",
        ]
        worst = max(self.max_abs_diff.items(), key=lambda kv: kv[1], default=("-", 0.0))
        lines.append(f"largest diff    {worst[1]:>8.2g}  ({worst[0]})")
        for m in self.mismatches[:10]:
            lines.append(f"  {m.transaction_id} {m.feature}: batch={m.batch!r} online={m.online!r}")
        lines.append("PARITY OK" if self.ok else "PARITY FAILED")
        return "\n".join(lines) + "\n"


PARITY_REL_TOL = 1e-9
"""Counts, flags and timestamps match exactly. Dollar sums differ only in float rounding: the
batch pipeline sums dollars through prefix sums, the online store sums integer cents."""

_MAX_REPORTED = 50


def check_parity(
    dataset: SyntheticDataset,
    table: FeatureTable | None = None,
    *,
    rel_tol: float = PARITY_REL_TOL,
) -> ParityReport:
    """Replay ``dataset`` event by event and compare each approved charge with the batch row.

    Each charge is scored online *before* its own attempt is recorded, exactly as it would be
    at authorization time.
    """
    table = table or build_features(dataset)
    batch = {row.transaction_id: row.values for row in table}
    store = OnlineFeatureStore()
    max_diff = dict.fromkeys(FEATURE_NAMES, 0.0)
    mismatches: list[Mismatch] = []
    count = rows = 0
    seen: set[str] = set()
    for event in replay(dataset):
        if isinstance(event, AttemptRecorded) and event.approved:
            expected = batch.get(event.authorization.transaction_id)
            if expected is not None:
                rows += 1
                seen.add(event.authorization.transaction_id)
                got = store.features(event.authorization)
                count += _compare(
                    event.authorization.transaction_id, expected, got, rel_tol, max_diff, mismatches
                )
        event.apply(store)
    missing = tuple(sorted(set(batch) - seen))
    return ParityReport(rows, max_diff, tuple(mismatches), count, missing)


def _compare(
    transaction_id: str,
    expected: Sequence[float],
    got: Sequence[float],
    rel_tol: float,
    max_diff: dict[str, float],
    out: list[Mismatch],
) -> int:
    bad = 0
    for name, b, o in zip(FEATURE_NAMES, expected, got, strict=True):
        diff = abs(b - o)
        max_diff[name] = max(max_diff[name], diff)
        if not math.isclose(b, o, rel_tol=rel_tol, abs_tol=1e-12):
            bad += 1
            if len(out) < _MAX_REPORTED:
                out.append(Mismatch(transaction_id, name, b, o))
    return bad


__all__ = [
    "AttemptRecorded",
    "Authorization",
    "CancelRequested",
    "CardUpdated",
    "CustomerCreated",
    "CustomerRecord",
    "DisputeFiled",
    "DuplicateEntityError",
    "Event",
    "Mismatch",
    "OnlineFeatureError",
    "OnlineFeatureStore",
    "OutOfOrderEventError",
    "ParityReport",
    "StoreStats",
    "UnknownEntityError",
    "check_parity",
    "replay",
]
