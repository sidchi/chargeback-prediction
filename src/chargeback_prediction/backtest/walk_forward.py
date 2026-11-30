"""Walk-forward (rolling-origin) backtest: how a model ages, and how often to retrain it.

``cbp train`` and ``cbp evaluate`` judge one model on one test window. That answers "is the
model good?" but not the two questions an owner of the model has to answer next: *is it still
good four months later?* and *how often should we retrain it?* A walk-forward backtest replays
history as a sequence of training dates (origins), each one seeing only what was knowable then:

::

    origin o₀            o₁            o₂            o₃
      │ train ├─ gap ─┤[ test₀ )
      │ train ──────── ├─ gap ─┤[ test₁ )
      │ train ────────────────── ├─ gap ─┤[ test₂ )
                                                     ... one origin per ``step_days``

At origin ``o`` the model trains on rows with ``created_at < o − label_gap_days``. With the
default gap equal to the network dispute window, every one of those labels was final by ``o``,
which is exactly what a team retraining on day ``o`` would have. The rows in the gap are not
dropped because they are uninteresting: their disputes had not arrived yet.

A **retraining cadence** decides which origin's model serves each test window. Monthly
retraining serves every window with a fresh model; quarterly serves three windows with the same
model, which is 0, 30 and 60 days older than a fresh one; "never" keeps the first model forever.
Every model is fitted once and shared across cadences, so comparing cadences costs no extra
training.

Each cadence is priced with the same :class:`~chargeback_prediction.evaluation.CostModel` as
``cbp evaluate`` (expected-cost blocking rule vs. approving everything), minus an explicit cost
per retrain. Cadences are compared with a *paired*, window-stratified bootstrap over charges,
because adjacent cadences serve many windows with the very same model and their savings are
strongly correlated. The recommendation is the **least frequent** cadence that

1. has no *staleness alerts*: windows where its calibration check alerts (``|z| ≥ z_alert``)
   while the most frequently retrained model's does not. A miscalibrated model breaks the
   expected-cost rule however well it ranks. Alerts the freshest model shares are events in the
   data (a seasonal spike in disputes, say) that no retraining schedule could have prevented,
   so they don't count against a cadence; and
2. is not demonstrably worse than the best cadence: the upper end of its paired interval for
   "net saving minus the best net saving" reaches zero.

Preferring the least frequent adequate cadence is deliberate. Every retrain is a deployment
with its own risk (a bad feature backfill, a silent label bug), so frequency has to earn its
place with a measurable saving.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.evaluation.costs import (
    CostModel,
    PolicyKind,
    PolicyOutcome,
    expected_cost_decisions,
    policy_outcome,
    row_costs,
)
from chargeback_prediction.evaluation.run import AMOUNT_FEATURE
from chargeback_prediction.modeling import (
    Classifier,
    FeatureMatrix,
    ModelKind,
    average_precision,
    brier_score,
    build_model,
    predict_risk,
)
from chargeback_prediction.monitoring import CalibrationCheck, MonitorConfig, Status
from chargeback_prediction.monitoring import calibration_check as _calibration_check
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

Cadence = int | None
"""Days between retrains; ``None`` means the first model is never retrained."""

DEFAULT_CADENCES: tuple[Cadence, ...] = (30, 90, 180, None)


def cadence_label(cadence: Cadence) -> str:
    named = {30: "monthly", 90: "quarterly", 180: "half-yearly", 365: "yearly"}
    if cadence is None:
        return "never (frozen)"
    return f"{named[cadence]} ({cadence} d)" if cadence in named else f"every {cadence} d"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    model: ModelKind = ModelKind.LOGREG
    step_days: int = 30
    """Length of each test window and the spacing between origins."""
    label_gap_days: int = MAX_DISPUTE_WINDOW_DAYS
    """Training uses rows created at least this long before the origin (labels final)."""
    min_train_days: int = 180
    """History required before the first origin's training window closes.

    Long enough to skip the cold start of a synthetic history, when every subscription is new
    and the first renewals have not happened yet.
    """
    train_window_days: int | None = None
    """``None`` trains on all history (expanding window); a number keeps only the latest days."""
    cadences: tuple[Cadence, ...] = DEFAULT_CADENCES
    retrain_cost_usd: float = 150.0
    """Illustrative cost of one retrain: compute, a validation run and a human sign-off."""
    costs: CostModel = field(default_factory=CostModel)
    min_window_rows: int = 500
    """Test windows with fewer matured rows are not scored (too few disputes to measure)."""
    z_warn: float = 2.0
    z_alert: float = 3.0
    n_resamples: int = DEFAULT_RESAMPLES
    level: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        if self.step_days < 1:
            raise ValueError("step_days must be >= 1")
        if self.label_gap_days < 0:
            raise ValueError("label_gap_days must be >= 0")
        if self.min_train_days < 1:
            raise ValueError("min_train_days must be >= 1")
        if self.train_window_days is not None and self.train_window_days < self.min_train_days:
            raise ValueError("train_window_days must be >= min_train_days")
        if not self.cadences:
            raise ValueError("at least one cadence is required")
        if len(set(self.cadences)) != len(self.cadences):
            raise ValueError("cadences must be distinct")
        for c in self.cadences:
            if c is not None and (c < self.step_days or c % self.step_days):
                raise ValueError(f"cadence {c} must be a positive multiple of step_days")
        if self.retrain_cost_usd < 0:
            raise ValueError("retrain_cost_usd must be >= 0")
        if self.min_window_rows < 1:
            raise ValueError("min_window_rows must be >= 1")
        if not 0.0 < self.z_warn < self.z_alert:
            raise ValueError("need 0 < z_warn < z_alert")
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must be in (0, 1)")

    def ordered_cadences(self) -> tuple[Cadence, ...]:
        """Most frequent first, ``None`` (never retrain) last."""
        return tuple(sorted(self.cadences, key=lambda c: float("inf") if c is None else c))


@dataclass(frozen=True, slots=True)
class TestWindow:
    """One test window of the backtest, independent of which model serves it."""

    __test__ = False  # not a pytest test class

    index: int
    start: datetime
    end: datetime
    """Exclusive."""
    rows: int
    """Matured rows: only these carry final labels and are scored."""
    label_coverage: float
    """Share of the window's charges whose dispute window had closed at snapshot time."""


@dataclass(frozen=True, slots=True)
class ServedWindow:
    """A test window as scored by the model one cadence had in production at the time."""

    window: TestWindow
    trained_at: datetime
    """Origin of the serving model: the day it was (re)trained."""
    train_end: datetime
    """Exclusive end of its training data; ``trained_at − label_gap_days``."""
    train_rows: int
    disputes: int
    pr_auc: float
    brier: float
    calibration: CalibrationCheck
    approve_all: PolicyOutcome
    policy: PolicyOutcome
    """Expected-cost blocking rule on this model's scores."""
    costs: FloatArray = field(repr=False)
    """Per-charge cost of ``policy``, aligned with the window's matured rows."""

    @property
    def data_age_days(self) -> int:
        """Days from the end of the training data to the start of the window."""
        return (self.window.start - self.train_end).days

    @property
    def days_since_retrain(self) -> int:
        return (self.window.start - self.trained_at).days

    @property
    def savings_per_1k(self) -> float:
        return self.approve_all.cost_per_1k - self.policy.cost_per_1k


@dataclass(frozen=True, slots=True)
class CadenceResult:
    cadence: Cadence
    windows: tuple[ServedWindow, ...]
    retrain_cost_usd: float

    @property
    def label(self) -> str:
        return cadence_label(self.cadence)

    @property
    def retrains(self) -> int:
        """Models trained, counting the first one (every cadence pays for that)."""
        return len({w.trained_at for w in self.windows})

    @property
    def rows(self) -> int:
        return sum(w.window.rows for w in self.windows)

    @property
    def gross_savings(self) -> float:
        """Dollars saved vs. approving everything, summed over all windows."""
        return sum(w.approve_all.total_cost - w.policy.total_cost for w in self.windows)

    @property
    def retraining_cost(self) -> float:
        return self.retrains * self.retrain_cost_usd

    @property
    def net_savings(self) -> float:
        return self.gross_savings - self.retraining_cost

    @property
    def net_savings_per_1k(self) -> float:
        return 1_000.0 * self.net_savings / self.rows

    @property
    def pr_aucs(self) -> FloatArray:
        return np.array([w.pr_auc for w in self.windows], dtype=np.float64)

    @property
    def worst_z(self) -> float:
        """Largest calibration |z| across windows, with its sign."""
        return max((w.calibration.z for w in self.windows), key=abs)

    @property
    def calibration_status(self) -> Status:
        return max(w.calibration.status for w in self.windows)

    @property
    def row_costs(self) -> FloatArray:
        return np.concatenate([w.costs for w in self.windows])


@dataclass(frozen=True, slots=True)
class BreakEven:
    """Retrain cost at which retraining ``frequent`` stops beating ``sparse``."""

    frequent: Cadence
    sparse: Cadence
    extra_retrains: int
    extra_gross_savings: float
    monthly_charges: float
    """Average charges per 30 days in the backtest, for scaling to other volumes."""

    @property
    def per_retrain(self) -> float:
        """Break-even cost per retrain at the backtest's traffic volume (≤ 0: never pays)."""
        return self.extra_gross_savings / self.extra_retrains

    def at_volume(self, charges_per_month: float) -> float:
        """Break-even per retrain if savings scale linearly with traffic."""
        return self.per_retrain * charges_per_month / self.monthly_charges


@dataclass(frozen=True, slots=True)
class BacktestReport:
    config: BacktestConfig
    data_start: datetime
    first_origin: datetime
    windows: tuple[TestWindow, ...]
    results: tuple[CadenceResult, ...]
    """One per cadence, most frequent first."""
    stale_alerts: dict[Cadence, int]
    """Per cadence: calibration alerts in windows where the freshest model did not alert."""
    best: Cadence
    """Highest net saving among eligible cadences (no staleness alerts)."""
    comparisons: dict[Cadence, Interval]
    """Per cadence: net saving per 1k charges minus the best cadence's, paired bootstrap."""
    recommended: Cadence
    break_evens: tuple[BreakEven, ...]

    def result(self, cadence: Cadence) -> CadenceResult:
        return next(r for r in self.results if r.cadence == cadence)

    @property
    def eligible(self) -> tuple[Cadence, ...]:
        """Cadences with no staleness alerts (the most frequent one always qualifies)."""
        return tuple(r.cadence for r in self.results if self.stale_alerts[r.cadence] == 0)

    def headline(self) -> str:
        """The recommended cadence and the evidence for it, in two or three sentences."""
        rec, best = self.result(self.recommended), self.result(self.best)
        parts = [
            f"{_schedule(rec.cadence)} is the recommended cadence: "
            f"${rec.net_savings_per_1k:,.0f} saved per 1,000 charges net of retraining"
        ]
        if rec is best:
            parts[0] += ", the most of any cadence without staleness alerts."
        elif rec.retrains == best.retrains:
            parts[0] += f", the same models as {best.label} over this horizon."
        else:
            diff = self.comparisons[rec.cadence]
            parts[0] += (
                f", within noise of {best.label} (difference {diff.estimate:+,.0f} "
                f"[{diff.low:+,.0f}, {diff.high:+,.0f}] per 1k) with "
                f"{best.retrains - rec.retrains} fewer retrains."
            )
        position = self.results.index(rec)
        sparser = self.results[position + 1] if position + 1 < len(self.results) else None
        if (
            sparser is not None
            and sparser.cadence is not None
            and self.stale_alerts[sparser.cadence]
        ):
            parts.append(
                f"{_schedule(sparser.cadence)} lets calibration slip in "
                f"{self.stale_alerts[sparser.cadence]} window(s) the fresher model handled."
            )
        frozen = next((r for r in self.results if r.cadence is None), None)
        if frozen is not None and frozen is not rec:
            fresh = self.results[0]
            pr = f"PR-AUC {frozen.pr_aucs.mean():.2f} vs. {fresh.pr_aucs.mean():.2f} {fresh.label}"
            if self.stale_alerts[None]:
                parts.append(
                    f"Never retraining is ruled out: calibration alerted in "
                    f"{self.stale_alerts[None]} window(s) where a fresh model's did not ({pr})."
                )
            else:
                d = self.comparisons[None]
                parts.append(
                    f"Never retraining stays calibrated but saves "
                    f"${frozen.net_savings_per_1k:,.0f} per 1k (difference {d.estimate:+,.0f} "
                    f"[{d.low:+,.0f}, {d.high:+,.0f}]; {pr})."
                )
        return " ".join(parts)

    def caveats(self) -> tuple[str, ...]:
        """Limits of this particular backtest a reader should know before trusting it."""
        notes: list[str] = []
        for a, b in itertools.pairwise(self.results):
            if a.retrains == b.retrains:
                notes.append(
                    f"{a.label} and {b.label} serve the same models over this "
                    f"{len(self.windows)}-window horizon; a longer history would separate them."
                )
        if len(self.windows) < 6:
            notes.append(
                f"Only {len(self.windows)} scored windows: too few to see a model age. Generate a "
                "longer history (e.g. `cbp generate --days 1095`)."
            )
        return tuple(notes)


def _schedule(cadence: Cadence) -> str:
    if cadence is None:
        return "Never retraining"
    return "Retraining " + cadence_label(cadence).split(" (")[0]


def _origins(
    data_start: datetime, last_mature: datetime, cfg: BacktestConfig
) -> list[tuple[datetime, datetime]]:
    first = data_start + timedelta(days=cfg.min_train_days + cfg.label_gap_days)
    step = timedelta(days=cfg.step_days)
    bounds: list[tuple[datetime, datetime]] = []
    lo = first
    while lo <= last_mature:
        bounds.append((lo, lo + step))
        lo += step
    return bounds


def _serving_origin(index: int, cadence: Cadence, step_days: int) -> int:
    """Index of the window whose origin trained the model serving window ``index``."""
    if cadence is None:
        return 0
    every = cadence // step_days
    return (index // every) * every


def walk_forward(matrix: FeatureMatrix, config: BacktestConfig | None = None) -> BacktestReport:
    """Replay ``matrix``'s history as a rolling-origin backtest and compare retrain cadences.

    Raises:
        ValueError: if the history is too short for one scored window, or a training window
            has no disputes.
    """
    cfg = config or BacktestConfig()
    if AMOUNT_FEATURE not in matrix.feature_names:
        raise ValueError(f"feature matrix has no {AMOUNT_FEATURE!r} column")
    mature = matrix.subset(matrix.mature)
    if len(mature) == 0:
        raise ValueError("no matured rows: every dispute window is still open")
    first = matrix.created_at[0]
    data_start = first.replace(hour=0, minute=0, second=0, microsecond=0)
    all_stamps = np.array([t.timestamp() for t in matrix.created_at])
    stamps = np.array([t.timestamp() for t in mature.created_at])
    amounts = mature.X[:, mature.feature_names.index(AMOUNT_FEATURE)]
    gap = timedelta(days=cfg.label_gap_days)

    windows: list[TestWindow] = []
    masks: list[BoolArray] = []
    for lo, hi in _origins(data_start, mature.created_at[-1], cfg):
        mask = (stamps >= lo.timestamp()) & (stamps < hi.timestamp())
        n = int(mask.sum())
        if n < cfg.min_window_rows or not mature.y[mask].any():
            continue
        total = int(((all_stamps >= lo.timestamp()) & (all_stamps < hi.timestamp())).sum())
        windows.append(
            TestWindow(index=len(windows), start=lo, end=hi, rows=n, label_coverage=n / total)
        )
        masks.append(mask)
    if not windows:
        raise ValueError(
            "history too short for a walk-forward backtest: need "
            f"{cfg.min_train_days + cfg.label_gap_days} days before the first test window and "
            f"{cfg.min_window_rows} matured rows in it"
        )
    # Origins are evenly spaced, so a skipped window would break the cadence arithmetic.
    contiguous = all(
        b.start - a.start == timedelta(days=cfg.step_days) for a, b in itertools.pairwise(windows)
    )
    if not contiguous:
        raise ValueError("a test window in the middle of the backtest has too few rows")

    monitor_cfg = MonitorConfig(z_warn=cfg.z_warn, z_alert=cfg.z_alert)
    needed = sorted(
        {_serving_origin(i, c, cfg.step_days) for c in cfg.cadences for i in range(len(windows))}
    )
    fitted: dict[int, tuple[Classifier, datetime, int]] = {}
    for i in needed:
        origin = windows[i].start
        train_end = origin - gap
        train_mask = stamps < train_end.timestamp()
        if cfg.train_window_days is not None:
            train_start = train_end - timedelta(days=cfg.train_window_days)
            train_mask &= stamps >= train_start.timestamp()
        labels = mature.y[train_mask]
        if not labels.any() or labels.all():
            raise ValueError(
                f"training window for origin {origin:%Y-%m-%d} needs both disputed and "
                "undisputed charges"
            )
        model = build_model(cfg.model, seed=cfg.seed)
        model.fit(mature.X[train_mask], mature.y[train_mask])
        fitted[i] = (model, train_end, int(train_mask.sum()))

    scored: dict[tuple[int, int], ServedWindow] = {}
    results: list[CadenceResult] = []
    for cadence in cfg.ordered_cadences():
        served: list[ServedWindow] = []
        for w, mask in zip(windows, masks, strict=True):
            o = _serving_origin(w.index, cadence, cfg.step_days)
            if (o, w.index) not in scored:
                model, train_end, train_rows = fitted[o]
                scored[(o, w.index)] = _score_window(
                    w,
                    model,
                    mature.X[mask],
                    mature.y[mask],
                    amounts[mask],
                    trained_at=windows[o].start,
                    train_end=train_end,
                    train_rows=train_rows,
                    cfg=cfg,
                    monitor_cfg=monitor_cfg,
                )
            served.append(scored[(o, w.index)])
        results.append(
            CadenceResult(
                cadence=cadence, windows=tuple(served), retrain_cost_usd=cfg.retrain_cost_usd
            )
        )

    strata = np.concatenate([np.full(w.rows, w.index) for w in windows])
    fresh_alerts = [w.calibration.status is Status.ALERT for w in results[0].windows]
    stale_alerts = {
        r.cadence: sum(
            w.calibration.status is Status.ALERT and not fresh
            for w, fresh in zip(r.windows, fresh_alerts, strict=True)
        )
        for r in results
    }
    eligible = [r for r in results if stale_alerts[r.cadence] == 0]
    best = max(eligible, key=lambda r: r.net_savings)
    comparisons = {r.cadence: _paired_difference(r, best, strata, cfg) for r in results}
    recommended = next(r.cadence for r in reversed(eligible) if comparisons[r.cadence].high >= 0.0)
    total_rows = sum(w.rows for w in windows)
    monthly = total_rows / (len(windows) * cfg.step_days / 30.0)
    break_evens = tuple(
        BreakEven(
            frequent=a.cadence,
            sparse=b.cadence,
            extra_retrains=a.retrains - b.retrains,
            extra_gross_savings=a.gross_savings - b.gross_savings,
            monthly_charges=monthly,
        )
        for a, b in itertools.pairwise(results)
        if a.retrains > b.retrains
    )
    return BacktestReport(
        config=cfg,
        data_start=data_start,
        first_origin=windows[0].start,
        windows=tuple(windows),
        results=tuple(results),
        stale_alerts=stale_alerts,
        best=best.cadence,
        comparisons=comparisons,
        recommended=recommended,
        break_evens=break_evens,
    )


def _score_window(
    window: TestWindow,
    model: Classifier,
    X: FloatArray,
    y: BoolArray,
    amounts: FloatArray,
    *,
    trained_at: datetime,
    train_end: datetime,
    train_rows: int,
    cfg: BacktestConfig,
    monitor_cfg: MonitorConfig,
) -> ServedWindow:
    scores = predict_risk(model, X)
    blocked = expected_cost_decisions(scores, amounts, cfg.costs)
    return ServedWindow(
        window=window,
        trained_at=trained_at,
        train_end=train_end,
        train_rows=train_rows,
        disputes=int(y.sum()),
        pr_auc=average_precision(y, scores),
        brier=brier_score(y, scores),
        calibration=_calibration_check(y, scores, monitor_cfg),
        approve_all=policy_outcome(PolicyKind.APPROVE_ALL, y, amounts, np.zeros_like(y), cfg.costs),
        policy=policy_outcome(PolicyKind.EXPECTED_COST, y, amounts, blocked, cfg.costs),
        costs=row_costs(y, amounts, blocked, cfg.costs),
    )


def _paired_difference(
    result: CadenceResult, best: CadenceResult, strata: npt.NDArray[np.int64], cfg: BacktestConfig
) -> Interval:
    """Net saving per 1k charges of ``result`` minus ``best``, resampling charges per window.

    Both cadences are scored on the same rows, so the per-row cost difference carries all the
    sampling noise; the retraining-cost difference is a constant shift.
    """
    diff = best.row_costs - result.row_costs  # positive where `result` is cheaper
    shift = -1_000.0 * (result.retraining_cost - best.retraining_cost) / diff.size

    def statistic(d: FloatArray) -> float:
        return float(1_000.0 * d.mean() + shift)

    if result.cadence == best.cadence:
        return Interval(0.0, 0.0, 0.0, cfg.level)
    return bootstrap(
        statistic,
        [diff],
        n_resamples=cfg.n_resamples,
        level=cfg.level,
        seed=cfg.seed,
        strata=strata,
    )
