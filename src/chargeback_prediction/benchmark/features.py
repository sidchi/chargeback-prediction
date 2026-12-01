"""Point-in-time features for the Kaggle benchmark.

The public dataset has four columns, so the synthetic pipeline's 30 features (reason codes,
account-updater events, retry history, subscription plans…) mostly don't exist. What it does
support is the signal that matters most for fraud chargebacks: how a card behaves *before*
the charge. Every feature below uses only transactions strictly earlier than the one being
scored (same card, or same issuer BIN), so it could be computed at authorization time.

Deliberately absent: the card's own earlier chargebacks. A chargeback arrives weeks after the
charge, so within a 30-day dataset almost none of them would be known at scoring time; using
the final labels would leak the future. The issuer-level risk feature is instead learned from
the training window only (see :func:`fit_bin_risk`).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from chargeback_prediction.benchmark.kaggle import CardTransaction

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

NO_HISTORY_HOURS = 24.0 * 31
"""``hours_since_prev_card_txn`` for a card's first transaction: longer than the dataset."""

BEHAVIOUR_FEATURES: tuple[str, ...] = (
    "amount",
    "hour_of_day",
    "is_night",
    "is_weekend",
    "network_visa",
    "network_mastercard",
    "card_prior_txns_1h",
    "card_prior_txns_24h",
    "card_prior_txns_7d",
    "card_prior_txns_all",
    "card_prior_amount_24h",
    "card_distinct_amounts_24h",
    "hours_since_prev_card_txn",
    "same_amount_as_prev",
    "bin_prior_txns_24h",
)
"""Features computed from the transactions themselves, with no labels involved."""

BIN_RISK_FEATURE = "bin_chargeback_rate"
"""Smoothed chargeback rate of the issuer BIN, fitted on the training window only."""

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "amount": "Transaction amount (currency not documented in the dataset).",
    "hour_of_day": "Hour of the local timestamp, 0-23.",
    "is_night": "1 between 00:00 and 05:59.",
    "is_weekend": "1 on Saturday or Sunday.",
    "network_visa": "1 when the BIN starts with 4.",
    "network_mastercard": "1 when the BIN starts with 2 or 5.",
    "card_prior_txns_1h": "Earlier transactions on the same card in the last hour.",
    "card_prior_txns_24h": "Earlier transactions on the same card in the last 24 hours.",
    "card_prior_txns_7d": "Earlier transactions on the same card in the last 7 days.",
    "card_prior_txns_all": "All earlier transactions on the same card in the dataset.",
    "card_prior_amount_24h": "Sum of the card's earlier amounts in the last 24 hours.",
    "card_distinct_amounts_24h": "Distinct amounts the card was charged in the last 24 hours.",
    "hours_since_prev_card_txn": f"Hours since the card's previous transaction "
    f"({NO_HISTORY_HOURS:.0f} if none).",
    "same_amount_as_prev": "1 when the amount equals the card's previous amount.",
    "bin_prior_txns_24h": "Earlier transactions from the same issuer BIN in the last 24 hours.",
    BIN_RISK_FEATURE: "Chargeback rate of the issuer BIN in the training window, shrunk "
    "towards the overall rate (fitted on training rows only).",
}


@dataclass(frozen=True, slots=True)
class BehaviourMatrix:
    """Label-free features for every transaction, in time order."""

    X: FloatArray
    y: BoolArray
    amounts: FloatArray
    created_at: tuple[datetime, ...]
    bins: tuple[str, ...]
    feature_names: tuple[str, ...] = BEHAVIOUR_FEATURES


def _count_since(times: Sequence[datetime], end: int, since: datetime) -> int:
    """How many of ``times[:end]`` (sorted) are at or after ``since``."""
    return end - bisect_left(times, since, 0, end)


def build_behaviour_features(transactions: Sequence[CardTransaction]) -> BehaviourMatrix:
    """Compute :data:`BEHAVIOUR_FEATURES` for transactions sorted by time."""
    if any(a.created_at > b.created_at for a, b in pairwise(transactions)):
        raise ValueError("transactions must be sorted by created_at")

    card_times: dict[str, list[datetime]] = defaultdict(list)
    card_amounts: dict[str, list[float]] = defaultdict(list)
    bin_times: dict[str, list[datetime]] = defaultdict(list)
    rows: list[list[float]] = []
    hour, day, week = timedelta(hours=1), timedelta(days=1), timedelta(days=7)

    # Transactions sharing a timestamp are not "earlier" than each other, so they are added to
    # the history only once the whole group has been featurised.
    i = 0
    while i < len(transactions):
        j = i
        while j < len(transactions) and transactions[j].created_at == transactions[i].created_at:
            j += 1
        group = transactions[i:j]
        for t in group:
            now, times, amounts = t.created_at, card_times[t.card_key], card_amounts[t.card_key]
            n = len(times)
            start_24h = bisect_left(times, now - day)
            recent_amounts = amounts[start_24h:]
            rows.append(
                [
                    t.amount,
                    float(now.hour),
                    float(now.hour < 6),
                    float(now.weekday() >= 5),
                    float(t.network == "visa"),
                    float(t.network == "mastercard"),
                    float(_count_since(times, n, now - hour)),
                    float(n - start_24h),
                    float(_count_since(times, n, now - week)),
                    float(n),
                    float(sum(recent_amounts)),
                    float(len(set(recent_amounts))),
                    (now - times[-1]).total_seconds() / 3600.0 if times else NO_HISTORY_HOURS,
                    float(bool(amounts) and amounts[-1] == t.amount),
                    float(_count_since(bin_times[t.bin6], len(bin_times[t.bin6]), now - day)),
                ]
            )
        for t in group:
            card_times[t.card_key].append(t.created_at)
            card_amounts[t.card_key].append(t.amount)
            bin_times[t.bin6].append(t.created_at)
        i = j

    return BehaviourMatrix(
        X=np.asarray(rows, dtype=np.float64).reshape(len(rows), len(BEHAVIOUR_FEATURES)),
        y=np.asarray([t.chargeback for t in transactions], dtype=np.bool_),
        amounts=np.asarray([t.amount for t in transactions], dtype=np.float64),
        created_at=tuple(t.created_at for t in transactions),
        bins=tuple(t.bin6 for t in transactions),
    )


@dataclass(frozen=True, slots=True)
class BinRisk:
    """Per-BIN chargeback rate with additive smoothing, learned from training rows."""

    rates: dict[str, float]
    prior: float
    strength: float

    def transform(self, bins: Sequence[str]) -> FloatArray:
        """Rate for each BIN; BINs unseen in training get the overall training rate."""
        return np.asarray([self.rates.get(b, self.prior) for b in bins], dtype=np.float64)


def fit_bin_risk(bins: Sequence[str], y: npt.ArrayLike, *, strength: float = 20.0) -> BinRisk:
    """``(chargebacks + strength·prior) / (transactions + strength)`` per BIN.

    The shrinkage keeps a BIN seen twice with one chargeback from scoring 50%: it needs about
    ``strength`` transactions before its own rate outweighs the overall one. Fit on the
    training window only; fitting on all rows would leak test labels into a feature.
    """
    labels = np.asarray(y, dtype=np.bool_)
    if labels.shape != (len(bins),) or labels.size == 0:
        raise ValueError("need one label per BIN and at least one row")
    if strength <= 0:
        raise ValueError("strength must be > 0")
    prior = float(labels.mean())
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for b, label in zip(bins, labels, strict=True):
        totals[b][0] += 1
        totals[b][1] += int(label)
    rates = {b: (pos + strength * prior) / (n + strength) for b, (n, pos) in totals.items()}
    return BinRisk(rates=rates, prior=prior, strength=strength)
