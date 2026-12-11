"""Replay the forecast from the first of each month and compare it with what then happened.

Each origin sees only what was known on that day (:meth:`History.known_at`). Two references show
what each ingredient buys:

* **persistence:** next months look like the last complete month. This is the dashboard most
  teams have;
* **no multiplier:** the same forecast without the recent-arrivals correction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import numpy.typing as npt

from chargeback_prediction.early_warning.calendar import Month
from chargeback_prediction.early_warning.forecast import (
    ForecastConfig,
    Quantiles,
    Scorer,
    forecast,
    model_scorer,
)
from chargeback_prediction.early_warning.history import History, to_days
from chargeback_prediction.early_warning.programmes import Programme
from chargeback_prediction.monitoring import Status

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Actual:
    count: int
    transactions: int
    ratio: float
    identified: bool


@dataclass(frozen=True, slots=True)
class Replay:
    """One forecast of one programme month, with the outcome."""

    programme: Programme
    origin: Month
    month: Month
    horizon: int
    actual: Actual
    ratio: Quantiles
    probability: float
    status: Status
    uncorrected: Quantiles
    persistence: Actual
    """The last complete month at the origin."""


@dataclass(frozen=True, slots=True)
class Score:
    """Accuracy of one programme at one horizon. Errors are absolute ratio errors in bps."""

    programme: Programme
    horizon: int
    months: int
    error_bps: float
    uncorrected_error_bps: float
    persistence_error_bps: float
    coverage: float
    """Share of actual ratios inside the forecast interval."""
    identified: int
    """Months that really were identified."""
    alerted: int
    """Identified months the forecast marked ALERT."""
    warned: int
    """Identified months the forecast marked WARN or ALERT."""
    false_alerts: int
    persistence_caught: int
    persistence_false: int


@dataclass(frozen=True, slots=True)
class BacktestResult:
    replays: tuple[Replay, ...]
    scores: tuple[Score, ...]
    interval: float

    @property
    def origins(self) -> tuple[Month, ...]:
        return tuple(sorted({r.origin for r in self.replays}))


def actual(history: History, programme: Programme, month: Month, fraud_reports: float) -> Actual:
    """What the network would have counted for ``month``."""
    mine = history.on_network(programme.network)
    start, end = to_days(month.start), to_days(month.end)
    filed = mine & (history.filed >= start) & (history.filed < end)
    count = int(filed.sum())
    if programme.counts_fraud_reports:
        count += round(fraud_reports * int((filed & history.fraud).sum()))
    base = month.shift(-programme.denominator_lag_months)
    made = (history.created >= to_days(base.start)) & (history.created < to_days(base.end))
    transactions = int((mine & made).sum())
    return Actual(
        count=count,
        transactions=transactions,
        ratio=count / transactions if transactions else 0.0,
        identified=programme.identifies(count, transactions),
    )


def origins(history: History, label_gap_days: int, min_train_days: int) -> tuple[Month, ...]:
    """Month starts with enough matured history behind them and a complete month ahead."""
    if len(history) == 0:
        return ()
    first = history.created[0]
    month = Month.of(history.observed_until).shift(-1)
    out: list[Month] = []
    while to_days(month.start - timedelta(days=label_gap_days + min_train_days)) >= first:
        if month.end <= history.observed_until:
            out.append(month)
        month = month.shift(-1)
    return tuple(reversed(out))


def _memoised(fit: Scorer) -> Scorer:
    """Fit once per origin: the corrected and uncorrected forecasts share their scores."""
    done: list[FloatArray] = []

    def score(train: History, rows: History) -> FloatArray:
        if not done:
            done.append(fit(train, rows))
        return done[0]

    return score


def backtest(
    history: History,
    config: ForecastConfig | None = None,
    *,
    min_train_days: int = 180,
    scorer: Scorer | None = None,
) -> BacktestResult:
    """Forecast from every feasible month start and score each month that completed.

    Raises:
        ValueError: if the history is too short for a single origin.
    """
    cfg = config or ForecastConfig()
    starts = origins(history, cfg.label_gap_days, min_train_days)
    if not starts:
        raise ValueError(
            f"history too short: need {cfg.label_gap_days + min_train_days} days before a "
            "complete month"
        )
    rate = cfg.fraud_reports_per_fraud_dispute
    replays: list[Replay] = []
    for origin in starts:
        score = _memoised(scorer or model_scorer(cfg.model, cfg.seed))
        full = forecast(history, origin.start, cfg, score)
        plain = forecast(history, origin.start, replace(cfg, recalibrate=False), score)
        for f, u in zip(full.months, plain.months, strict=True):
            if f.month.end > history.observed_until:
                continue
            replays.append(
                Replay(
                    programme=f.programme,
                    origin=origin,
                    month=f.month,
                    horizon=f.horizon,
                    actual=actual(history, f.programme, f.month, rate),
                    ratio=f.ratio,
                    probability=f.probability,
                    status=f.status,
                    uncorrected=u.ratio,
                    persistence=actual(history, f.programme, origin.shift(-1), rate),
                )
            )
    return BacktestResult(
        replays=tuple(replays), scores=summarise(replays, cfg), interval=cfg.interval
    )


def summarise(replays: list[Replay], config: ForecastConfig) -> tuple[Score, ...]:
    out: list[Score] = []
    for programme in config.programmes:
        for horizon in range(1, config.horizon_months + 1):
            group = [r for r in replays if r.programme == programme and r.horizon == horizon]
            if not group:
                continue
            real = np.array([r.actual.ratio for r in group])
            hit = [r for r in group if r.actual.identified]
            miss = [r for r in group if not r.actual.identified]

            def error(values: list[float], truth: FloatArray = real) -> float:
                return float(np.mean(np.abs(np.array(values) - truth)) * 10_000)

            out.append(
                Score(
                    programme=programme,
                    horizon=horizon,
                    months=len(group),
                    error_bps=error([r.ratio.median for r in group]),
                    uncorrected_error_bps=error([r.uncorrected.median for r in group]),
                    persistence_error_bps=error([r.persistence.ratio for r in group]),
                    coverage=float(
                        np.mean([r.ratio.low <= r.actual.ratio <= r.ratio.high for r in group])
                    ),
                    identified=len(hit),
                    alerted=sum(r.status is Status.ALERT for r in hit),
                    warned=sum(r.status in (Status.WARN, Status.ALERT) for r in hit),
                    false_alerts=sum(r.status is Status.ALERT for r in miss),
                    persistence_caught=sum(r.persistence.identified for r in hit),
                    persistence_false=sum(r.persistence.identified for r in miss),
                )
            )
    return tuple(out)
