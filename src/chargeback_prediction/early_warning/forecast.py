"""Forecast each network's monthly dispute ratio before the disputes arrive.

A dashboard that plots last month's ratio is reporting on charges that are up to four months
old. Most of next month's disputes will come from charges that **already exist** and are still
inside their dispute window, and the merchant has a risk score for every one of them. For a
month that starts at or after the as-of instant, the count is built from three parts:

1. **Arrived:** disputes already filed in that month (only non-zero for the current month).
2. **Booked:** for each charge not yet disputed, the probability its dispute arrives inside the
   month, from its score and the delay distribution (:mod:`.delay`).
3. **Not yet booked:** charges still to be made, at the recent daily volume and mean score.

The model is fitted on charges whose dispute window had closed at the as-of instant, so every
training label is final. A model trained on old behaviour drifts, so the forecast carries one
self-correction: a multiplier comparing the disputes that have arrived on *newer* (out-of-sample)
charges with the number the model expected by now. It has a Gamma posterior with prior mean 1,
which both shrinks it when evidence is thin and puts model-level uncertainty into the intervals.

Intervals come from simulation: draw the multiplier, draw the dispute count (Poisson), add
fraud reports for Visa, draw the transactions still to come, and take quantiles of the ratio.
Independent per-charge noise alone would give intervals far too narrow, because when the model
is wrong it is wrong about every charge at once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import numpy.typing as npt

from chargeback_prediction.early_warning.calendar import Month
from chargeback_prediction.early_warning.delay import DelayDistribution
from chargeback_prediction.early_warning.history import History, to_days
from chargeback_prediction.early_warning.programmes import DEFAULT_PROGRAMMES, Programme
from chargeback_prediction.modeling import ModelKind, build_model, predict_risk
from chargeback_prediction.monitoring import Status
from chargeback_prediction.reason_codes import Network
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS

FloatArray = npt.NDArray[np.float64]

Scorer = Callable[[History, History], FloatArray]
"""``(training rows, rows to score) -> P(dispute)``."""


@dataclass(frozen=True, slots=True)
class ForecastConfig:
    programmes: tuple[Programme, ...] = DEFAULT_PROGRAMMES
    model: ModelKind = ModelKind.LOGREG
    horizon_months: int = 3
    """Months forecast, starting with the one containing the as-of instant."""
    label_gap_days: int = MAX_DISPUTE_WINDOW_DAYS
    volume_window_days: int = 90
    """Recent days that set the volume and mean score of charges not yet made."""
    recalibrate: bool = True
    cohort_days: int = 30
    """Width of the charge cohorts used to measure how unevenly the model misses."""
    prior_disputes: float = 20.0
    """Strength of the "model is right" prior on the multiplier, in pseudo-disputes."""
    min_training_disputes: int = 50
    interval: float = 0.80
    alert_probability: float = 0.5
    """ALERT when the month is more likely than not to be identified."""
    warn_probability: float = 0.1
    early_fraction: float = 0.8
    """Early-warning line, as a share of both the ratio and count thresholds."""
    n_sims: int = 20_000
    fraud_reports_per_fraud_dispute: float = 1.0
    """Assumed TC40 reports per fraud-coded Visa dispute (the synthetic data has no TC40s)."""
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.programmes:
            raise ValueError("at least one programme is required")
        if self.horizon_months < 1:
            raise ValueError("horizon_months must be >= 1")
        if min(self.label_gap_days, self.volume_window_days, self.cohort_days) < 1:
            raise ValueError("label_gap_days, volume_window_days and cohort_days must be >= 1")
        if self.prior_disputes <= 0:
            raise ValueError("prior_disputes must be positive")
        if self.min_training_disputes < 1:
            raise ValueError("min_training_disputes must be >= 1")
        if not 0.0 < self.interval < 1.0:
            raise ValueError("interval must be in (0, 1)")
        if not 0.0 < self.warn_probability <= self.alert_probability <= 1.0:
            raise ValueError("need 0 < warn_probability <= alert_probability <= 1")
        if not 0.0 < self.early_fraction <= 1.0:
            raise ValueError("early_fraction must be in (0, 1]")
        if self.n_sims < 1:
            raise ValueError("n_sims must be >= 1")
        if not 0.0 <= self.fraud_reports_per_fraud_dispute <= 1.0:
            raise ValueError("fraud_reports_per_fraud_dispute must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class Quantiles:
    low: float
    median: float
    high: float


@dataclass(frozen=True, slots=True)
class MonthForecast:
    programme: Programme
    month: Month
    horizon: int
    """1 for the month containing the as-of instant."""
    arrived: int
    """Items already counted against this month."""
    expected_booked: float
    """Further disputes expected from charges that already exist."""
    expected_unbooked: float
    """Disputes expected from charges not made yet."""
    count: Quantiles
    transactions: Quantiles
    ratio: Quantiles
    probability: float
    """P(both the ratio and the count threshold are reached)."""
    early_probability: float
    """P(both reach the early-warning share of their thresholds)."""
    status: Status

    @property
    def booked_share(self) -> float:
        """Share of the expected disputes already determined by existing charges."""
        known = self.arrived + self.expected_booked
        total = known + self.expected_unbooked
        return known / total if total > 0 else 1.0

    @property
    def headroom(self) -> int:
        """Items the median month can still absorb before identification; <= 0 is over."""
        return self.programme.trigger_count(self.transactions.median) - round(self.count.median)


@dataclass(frozen=True, slots=True)
class Forecast:
    as_of: datetime
    training_rows: int
    training_disputes: int
    multiplier: float
    """Posterior mean of arrived over expected disputes on out-of-sample charges."""
    multiplier_observed: int
    multiplier_expected: float
    dispersion: float
    """Coefficient of variation of arrived/expected between charge cohorts, beyond chance."""
    months: tuple[MonthForecast, ...]

    @property
    def status(self) -> Status:
        return max((m.status for m in self.months), default=Status.PENDING)

    def for_programme(self, key: str) -> tuple[MonthForecast, ...]:
        return tuple(m for m in self.months if m.programme.key == key)


def model_scorer(kind: ModelKind, seed: int = 0) -> Scorer:
    """Fit a baseline model on the training rows and score the others."""

    def score(train: History, rows: History) -> FloatArray:
        model = build_model(kind, seed=seed)
        model.fit(train.X, np.isfinite(train.filed))
        return predict_risk(model, rows.X)

    return score


def _slice(history: History, start: int, stop: int) -> History:
    return History(
        X=history.X[start:stop],
        created=history.created[start:stop],
        filed=history.filed[start:stop],
        visa=history.visa[start:stop],
        fraud=history.fraud[start:stop],
        observed_until=history.observed_until,
    )


def cohort_dispersion(
    observed: npt.NDArray[np.bool_],
    expected: FloatArray,
    cohort: npt.NDArray[np.int64],
    *,
    min_expected: float = 10.0,
) -> float:
    """How much more arrived/expected varies between cohorts than chance explains.

    A method-of-moments random effect: if each cohort's count were Poisson around one common
    multiplier times its expectation ``e``, then ``E[(o − m e)²] = m e``. Anything above that is
    cohort-to-cohort model error, returned as a coefficient of variation. Cohorts expecting
    fewer than ``min_expected`` disputes are too noisy to count.
    """
    arrived = np.bincount(cohort, weights=observed.astype(np.float64))
    due = np.bincount(cohort, weights=expected)
    use = due >= min_expected
    if int(use.sum()) < 2:
        return 0.0
    arrived, due = arrived[use], due[use]
    mean = due * (arrived.sum() / due.sum())
    if np.any(mean <= 0):
        return 0.0
    excess = float(np.mean(((arrived - mean) ** 2 - mean) / mean**2))
    return float(np.sqrt(max(excess, 0.0)))


@dataclass(frozen=True, slots=True)
class _State:
    """Everything derived from the as-of view that every programme and month shares."""

    now: float
    known: History
    open_rows: History
    """Charges younger than the dispute window: out of sample and still able to dispute."""
    scores: FloatArray
    delay: DelayDistribution
    fraud_share: float
    """Share of mature Visa disputes that are fraud-coded."""


def _items(history: History, mask: npt.NDArray[np.bool_], programme: Programme, rate: float) -> int:
    """Programme count for the disputed rows in ``mask`` (disputes, plus fraud reports)."""
    disputes = int(mask.sum())
    if not programme.counts_fraud_reports:
        return disputes
    return disputes + round(rate * int((mask & history.fraud).sum()))


def forecast(
    history: History,
    as_of: datetime | None = None,
    config: ForecastConfig | None = None,
    scorer: Scorer | None = None,
) -> Forecast:
    """Forecast each programme's monthly count and ratio from what was known at ``as_of``.

    Args:
        history: Charges and disputes; anything at or after ``as_of`` is ignored.
        as_of: Forecast instant. Defaults to the end of the data.
        config: Programmes, horizon, thresholds and simulation settings.
        scorer: Replaces the baseline model, e.g. to forecast with a registry champion.

    Raises:
        ValueError: if there is too little matured history to fit a model, or no recent charges.
    """
    cfg = config or ForecastConfig()
    instant = as_of or history.observed_until + timedelta(seconds=1)
    if instant > history.observed_until + timedelta(days=1):
        raise ValueError(
            f"as-of {instant:%Y-%m-%d} is after the data ends ({history.observed_until:%Y-%m-%d})"
        )
    known = history.known_at(instant)
    now = to_days(instant)

    split = int(np.searchsorted(known.created, now - cfg.label_gap_days, side="left"))
    train, open_rows = _slice(known, 0, split), _slice(known, split, len(known))
    disputed = np.isfinite(train.filed)
    if int(disputed.sum()) < cfg.min_training_disputes:
        raise ValueError(
            f"only {int(disputed.sum())} disputes on matured charges at {instant:%Y-%m-%d}; "
            f"need {cfg.min_training_disputes}"
        )
    if len(open_rows) == 0:
        raise ValueError(f"no charges in the {cfg.label_gap_days} days before {instant:%Y-%m-%d}")

    score = scorer or model_scorer(cfg.model, cfg.seed)
    visa_disputes = disputed & train.visa
    state = _State(
        now=now,
        known=known,
        open_rows=open_rows,
        scores=score(train, open_rows),
        delay=DelayDistribution.fit(train.filed[disputed] - train.created[disputed]),
        fraud_share=(float(train.fraud[visa_disputes].mean()) if visa_disputes.any() else 0.0),
    )

    observed = int(np.isfinite(open_rows.filed).sum())
    expected = float(np.sum(state.scores * state.delay.cdf(now - open_rows.created)))
    shape, rate = cfg.prior_disputes + observed, cfg.prior_disputes + expected
    multiplier = shape / rate if cfg.recalibrate else 1.0

    age = now - open_rows.created
    dispersion = cohort_dispersion(
        np.isfinite(open_rows.filed),
        state.scores * state.delay.cdf(age),
        (age // cfg.cohort_days).astype(np.int64),
    )

    rng = np.random.default_rng(cfg.seed)
    # One set of multiplier draws for all months and programmes: if the model runs hot, it
    # runs hot everywhere, and HECM can never look likelier than ECM.
    multipliers = (
        rng.gamma(shape, 1.0 / rate, cfg.n_sims) if cfg.recalibrate else np.ones(cfg.n_sims)
    )
    if dispersion > 0:
        k = 1.0 / dispersion**2
        multipliers = multipliers * rng.gamma(k, 1.0 / k, cfg.n_sims)

    months: list[MonthForecast] = []
    first = Month.of(instant)
    for h in range(cfg.horizon_months):
        month = first.shift(h)
        for network in Network:
            group = [p for p in cfg.programmes if p.network is network]
            if group:
                months += _forecast_month(state, group, month, h + 1, multipliers, rng, cfg)
    return Forecast(
        as_of=instant,
        training_rows=len(train),
        training_disputes=int(disputed.sum()),
        multiplier=multiplier,
        multiplier_observed=observed,
        multiplier_expected=expected,
        dispersion=dispersion,
        months=tuple(months),
    )


def _forecast_month(
    state: _State,
    programmes: list[Programme],
    month: Month,
    horizon: int,
    multipliers: FloatArray,
    rng: np.random.Generator,
    cfg: ForecastConfig,
) -> list[MonthForecast]:
    """Forecast one network's month once, then judge it against each of its programmes."""
    network = programmes[0].network
    now, known, rows = state.now, state.known, state.open_rows
    start, end = to_days(month.start), to_days(month.end)
    ahead = max(start, now)

    # Booked charges: not yet disputed, on this network.
    mine = rows.on_network(network) & ~np.isfinite(rows.filed)
    created, p = rows.created[mine], state.scores[mine]
    booked = float(
        np.sum(state.delay.arrival_between(p, now - created, ahead - created, end - created))
    )

    # Charges not made yet: recent volume and mean score, one cohort per remaining day.
    recent = rows.on_network(network) & (rows.created >= now - cfg.volume_window_days)
    window = min(cfg.volume_window_days, cfg.label_gap_days)
    daily = float(recent.sum()) / window
    mean_score = float(state.scores[recent].mean()) if recent.any() else 0.0
    edges = np.append(np.arange(now, end, 1.0), end)
    widths = np.diff(edges)
    made = edges[:-1] + widths / 2
    arrival = state.delay.cdf(end - made) - state.delay.cdf(ahead - made)
    unbooked = float(daily * mean_score * np.sum(widths * arrival))

    n = len(multipliers)
    new_disputes = rng.poisson(multipliers * (booked + unbooked))
    new_reports = rng.binomial(
        new_disputes, state.fraud_share * cfg.fraud_reports_per_fraud_dispute
    )
    on_network = known.on_network(network)
    arrived_mask = on_network & (known.filed >= start) & (known.filed < end)

    transaction_draws: dict[int, FloatArray] = {}
    out: list[MonthForecast] = []
    for programme in programmes:
        lag = programme.denominator_lag_months
        if lag not in transaction_draws:
            base = month.shift(-lag)
            lo, hi = to_days(base.start), to_days(base.end)
            settled = int((on_network & (known.created >= lo) & (known.created < hi)).sum())
            remaining = max(0.0, hi - max(lo, now))
            transaction_draws[lag] = settled + rng.poisson(daily * remaining, n).astype(float)
        transactions = transaction_draws[lag]

        arrived = _items(known, arrived_mask, programme, cfg.fraud_reports_per_fraud_dispute)
        counts = arrived + new_disputes
        per_dispute = 1.0
        if programme.counts_fraud_reports:
            counts = counts + new_reports
            per_dispute += state.fraud_share * cfg.fraud_reports_per_fraud_dispute
        ratios = np.divide(counts, transactions, out=np.zeros(n), where=transactions > 0)

        probability = _share_reaching(programme, 1.0, counts, ratios)
        early = _share_reaching(programme, cfg.early_fraction, counts, ratios)
        if probability >= cfg.alert_probability:
            status = Status.ALERT
        elif probability >= cfg.warn_probability or early >= cfg.alert_probability:
            status = Status.WARN
        else:
            status = Status.OK
        mean_multiplier = float(multipliers.mean())
        out.append(
            MonthForecast(
                programme=programme,
                month=month,
                horizon=horizon,
                arrived=arrived,
                expected_booked=booked * mean_multiplier * per_dispute,
                expected_unbooked=unbooked * mean_multiplier * per_dispute,
                count=_quantiles(counts.astype(np.float64), cfg.interval),
                transactions=_quantiles(transactions, cfg.interval),
                ratio=_quantiles(ratios, cfg.interval),
                probability=probability,
                early_probability=early,
                status=status,
            )
        )
    return out


def _share_reaching(
    programme: Programme, share: float, counts: npt.NDArray[np.int64], ratios: FloatArray
) -> float:
    """Share of draws at or above ``share`` of both thresholds (ratio 0 when no transactions)."""
    hit = (counts >= share * programme.min_count) & (
        ratios >= share * programme.ratio_threshold - 1e-12
    )
    return float(np.mean(hit))


def _quantiles(draws: FloatArray, level: float) -> Quantiles:
    tail = (1.0 - level) / 2.0
    low, median, high = np.quantile(draws, [tail, 0.5, 1.0 - tail])
    return Quantiles(low=float(low), median=float(median), high=float(high))
