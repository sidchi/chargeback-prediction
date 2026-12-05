"""One definition of the feature vector, shared by the batch and online engines.

Training/serving skew usually starts as two copies of the same formula that drift apart. Here
the formulas live once, in :func:`feature_vector`. The two engines differ only in how they
answer "how many attempts in the last hour?" and similar history questions:

* :mod:`~chargeback_prediction.features.pipeline` (batch) answers them from sorted timelines
  of the whole dataset, for every historical charge at once.
* :mod:`~chargeback_prediction.features.online` (serving) answers them from incremental
  per-customer state, for the one authorization being scored now.

Both hand their answers to :func:`feature_vector` as a :class:`HistorySnapshot` (and a
:class:`SubscriptionSnapshot` for subscription charges), so the only code that can disagree is
the history bookkeeping, and the parity test (``tests/test_online.py``) checks exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from chargeback_prediction.features.spec import FEATURE_NAMES, HISTORY_CAP_DAYS
from chargeback_prediction.reason_codes import Network
from chargeback_prediction.synthetic.schema import Plan, TransactionKind

_SECONDS_PER_DAY = 86_400.0

# Look-back windows. Both engines import these, so a window can't change in one engine only.
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
WEEK = timedelta(days=7)
DECLINE_LOOKBACK = timedelta(days=30)
CARD_UPDATE_LOOKBACK = timedelta(days=90)


class ChargeAttempt(Protocol):
    """What the feature vector reads from the charge being scored.

    Satisfied by a historical :class:`~chargeback_prediction.synthetic.schema.Transaction` and
    by a live :class:`~chargeback_prediction.features.online.Authorization`, which has no
    outcome yet.
    """

    @property
    def created_at(self) -> datetime: ...
    @property
    def kind(self) -> TransactionKind: ...
    @property
    def amount_cents(self) -> int: ...
    @property
    def network(self) -> Network: ...
    @property
    def bin_country(self) -> str: ...
    @property
    def ip_country(self) -> str | None: ...
    @property
    def attempt(self) -> int: ...


class CustomerProfile(Protocol):
    """Static account attributes. Notably *not* the synthetic ``persona`` label."""

    @property
    def created_at(self) -> datetime: ...
    @property
    def country(self) -> str: ...
    @property
    def email_domain_type(self) -> str: ...
    @property
    def bin_country(self) -> str: ...


@dataclass(frozen=True, slots=True)
class HistorySnapshot:
    """The customer's history as seen strictly before the charge's timestamp."""

    attempts_1h: int
    attempts_24h: int
    attempts_7d: int
    declines_24h: int
    declines_30d: int
    approved_usd_24h: float
    last_attempt_at: datetime | None
    au_updates_90d: int
    customer_card_updates_90d: int
    last_card_update_at: datetime | None
    prior_disputes: int
    prior_fraud_disputes: int
    last_dispute_at: datetime | None


@dataclass(frozen=True, slots=True)
class SubscriptionSnapshot:
    """The charge's subscription as seen strictly before the charge's timestamp."""

    plan: Plan
    started_at: datetime
    cancel_requested_at: datetime | None
    """Only set if the cancel request happened before the charge."""
    prior_approved_renewals: int
    prior_declines: int


def days_between(start: datetime, end: datetime) -> float:
    """Days from ``start`` to ``end``, floored at zero."""
    return max(0.0, (end - start).total_seconds() / _SECONDS_PER_DAY)


def days_since(last: datetime | None, at: datetime) -> float:
    """Days since ``last``, capped at :data:`HISTORY_CAP_DAYS` (also the value for never)."""
    return HISTORY_CAP_DAYS if last is None else min(HISTORY_CAP_DAYS, days_between(last, at))


def feature_vector(
    charge: ChargeAttempt,
    customer: CustomerProfile,
    history: HistorySnapshot,
    subscription: SubscriptionSnapshot | None,
) -> tuple[float, ...]:
    """The model input for one charge, in :data:`FEATURE_NAMES` order."""
    t = charge.created_at
    ip_missing = charge.ip_country is None

    if subscription is None:
        plan_is_annual = sub_age = renewals = sub_declines = after_cancel = 0.0
    else:
        s = subscription
        plan_is_annual = float(s.plan is Plan.ANNUAL)
        sub_age = days_between(s.started_at, t)
        renewals = float(s.prior_approved_renewals)
        sub_declines = float(s.prior_declines)
        after_cancel = float(s.cancel_requested_at is not None and s.cancel_requested_at < t)

    h = history
    values = {
        "amount_usd": charge.amount_cents / 100,
        "is_initial": float(charge.kind is TransactionKind.INITIAL),
        "is_renewal": float(charge.kind is TransactionKind.RENEWAL),
        "is_one_off": float(charge.kind is TransactionKind.ONE_OFF),
        "is_mastercard": float(charge.network is Network.MASTERCARD),
        "attempt": float(charge.attempt),
        "account_age_days": days_between(customer.created_at, t),
        "email_disposable": float(customer.email_domain_type == "disposable"),
        "email_freemail": float(customer.email_domain_type == "freemail"),
        "ip_missing": float(ip_missing),
        "ip_bin_mismatch": float(not ip_missing and charge.ip_country != charge.bin_country),
        "billing_bin_mismatch": float(customer.country != customer.bin_country),
        "attempts_1h": float(h.attempts_1h),
        "attempts_24h": float(h.attempts_24h),
        "attempts_7d": float(h.attempts_7d),
        "declines_24h": float(h.declines_24h),
        "declines_30d": float(h.declines_30d),
        "approved_usd_24h": h.approved_usd_24h,
        "days_since_prev_attempt": days_since(h.last_attempt_at, t),
        "au_updates_90d": float(h.au_updates_90d),
        "customer_card_updates_90d": float(h.customer_card_updates_90d),
        "days_since_card_update": days_since(h.last_card_update_at, t),
        "plan_is_annual": plan_is_annual,
        "subscription_age_days": sub_age,
        "prior_approved_renewals": renewals,
        "prior_subscription_declines": sub_declines,
        "charged_after_cancel_request": after_cancel,
        "prior_disputes": float(h.prior_disputes),
        "prior_fraud_disputes": float(h.prior_fraud_disputes),
        "days_since_last_dispute": days_since(h.last_dispute_at, t),
    }
    return tuple(values[name] for name in FEATURE_NAMES)
