"""Backtest static, rolling and adaptive conformal calibration on walk-forward origins.

::

    ─ train ─┤◀ gap ▶├─ calibration ─┤◀ gap ▶├ window 0 │ window 1 │ ... ▶ time
                                          first origin

One model is trained and then frozen, so every difference between schemes comes from how the
thresholds are chosen, not from a different model. All schemes start from the same calibration
window and are identical at the first origin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import numpy.typing as npt

from chargeback_prediction.conformal.adaptive import Scheme, Step, Stream, replay
from chargeback_prediction.conformal.run import AMOUNT_FEATURE, CoverageRow, coverage_row
from chargeback_prediction.conformal.triage import ReviewDesk, review_queue_row_costs
from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.evaluation.costs import CostModel
from chargeback_prediction.modeling import FeatureMatrix, ModelKind, build_model, predict_risk
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS

FloatArray = npt.NDArray[np.float64]

DEFAULT_GAMMAS: tuple[float, ...] = (0.01, 0.05, 0.2)
"""Step sizes shown in the sensitivity table, next to the configured one."""


@dataclass(frozen=True, slots=True)
class AdaptiveConfig:
    model: ModelKind = ModelKind.LOGREG
    alpha_dispute: float = 0.10
    alpha_clean: float = 0.10
    min_train_days: int = 180
    calibration_days: int = 90
    step_days: int = 30
    label_gap_days: int = MAX_DISPUTE_WINDOW_DAYS
    gamma: float = 0.05
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    min_window_rows: int = 500
    costs: CostModel = field(default_factory=CostModel)
    desk: ReviewDesk = field(default_factory=ReviewDesk)
    n_resamples: int = DEFAULT_RESAMPLES
    level: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("alpha_dispute", "alpha_clean", "level"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        for name in ("min_train_days", "calibration_days", "step_days", "min_window_rows"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.label_gap_days < 0:
            raise ValueError("label_gap_days must be >= 0")
        if self.gamma < 0 or any(g < 0 for g in self.gammas):
            raise ValueError("gamma must be >= 0")


@dataclass(frozen=True, slots=True)
class WindowRow:
    start: datetime
    n: int
    disputes: int
    dispute_coverage: CoverageRow
    clean_coverage: CoverageRow
    queue_share: float
    alpha_dispute: float
    alpha_clean: float


@dataclass(frozen=True, slots=True)
class SchemeResult:
    scheme: Scheme
    gamma: float
    windows: tuple[WindowRow, ...]
    dispute_coverage: CoverageRow
    clean_coverage: CoverageRow
    queue_share: float
    cost_per_1k: float
    vs_static_per_1k: Interval
    """Paired saving over static calibration on the same charges; positive means cheaper."""

    def _rows(self, label: str) -> list[CoverageRow]:
        """One class's coverage per window, skipping windows with none of that class."""
        rows = (
            w.dispute_coverage if label == "dispute" else w.clean_coverage for w in self.windows
        )
        return [r for r in rows if r.n]

    def mean_gap(self, label: str) -> float:
        """Charge-weighted mean distance of a window's coverage from its target."""
        rows = self._rows(label)
        return sum(r.n * abs(r.rate - r.target) for r in rows) / sum(r.n for r in rows)

    def worst(self, label: str) -> float:
        return min(r.rate for r in self._rows(label))

    def windows_below_target(self, label: str) -> int:
        """Windows whose whole coverage interval sits under the target."""
        return sum(r.below_target for r in self._rows(label))


@dataclass(frozen=True, slots=True)
class AdaptiveReport:
    config: AdaptiveConfig
    train_rows: int
    train_end: datetime
    calibration_start: datetime
    calibration_end: datetime
    origins: tuple[datetime, ...]
    results: tuple[SchemeResult, ...]
    """One per :class:`Scheme`, static first, at the configured ``gamma``."""
    sensitivity: tuple[SchemeResult, ...]
    """Plain ACI at each of the other step sizes."""
    first_feedback_window: int | None
    """Index of the first window whose thresholds could use any feedback."""

    def result(self, scheme: Scheme) -> SchemeResult:
        return next(r for r in self.results if r.scheme is scheme)


def _date(stamp: float) -> datetime:
    return datetime.fromtimestamp(stamp, tz=UTC)


def run_adaptive(matrix: FeatureMatrix, config: AdaptiveConfig | None = None) -> AdaptiveReport:
    """Train once, then replay every calibration scheme over walk-forward origins.

    Raises:
        ValueError: if the history is too short for one window, or training or calibration
            lacks a class.
    """
    cfg = config or AdaptiveConfig()
    if AMOUNT_FEATURE not in matrix.feature_names:
        raise ValueError(f"feature matrix has no {AMOUNT_FEATURE!r} column")
    mature = matrix.subset(matrix.mature)
    if len(mature) == 0:
        raise ValueError("no matured rows: every dispute window is still open")
    gap = timedelta(days=cfg.label_gap_days)
    step = timedelta(days=cfg.step_days)
    data_start = matrix.created_at[0].replace(hour=0, minute=0, second=0, microsecond=0)
    train_end = data_start + timedelta(days=cfg.min_train_days)
    cal_start = train_end + gap
    cal_end = cal_start + timedelta(days=cfg.calibration_days)
    stamps = np.array([t.timestamp() for t in mature.created_at])

    origins: list[datetime] = []
    origin = cal_end + gap
    while origin <= mature.created_at[-1]:
        in_window = (stamps >= origin.timestamp()) & (stamps < (origin + step).timestamp())
        if in_window.sum() < cfg.min_window_rows or not mature.y[in_window].any():
            break  # stop at the first thin window, normally the tail where labels run out
        origins.append(origin)
        origin += step
    if not origins:
        needed = cfg.min_train_days + cfg.calibration_days + 2 * cfg.label_gap_days
        raise ValueError(
            f"history too short: need {needed} days before the first window and "
            f"{cfg.min_window_rows} matured rows in it; try `cbp generate --customers 20000 "
            "--days 1095`"
        )

    train_mask = stamps < train_end.timestamp()
    labels = mature.y[train_mask]
    if not labels.any() or labels.all():
        raise ValueError("the training window needs both disputed and undisputed charges")
    model = build_model(cfg.model, seed=cfg.seed)
    model.fit(mature.X[train_mask], labels)

    # Score only what the model did not train on.
    held_out = mature.subset(stamps >= cal_start.timestamp())
    stream = Stream(
        p=predict_risk(model, held_out.X),
        y=held_out.y,
        stamps=np.array([t.timestamp() for t in held_out.created_at]),
    )
    amounts = held_out.X[:, held_out.feature_names.index(AMOUNT_FEATURE)]
    tested = slice(
        stream.index(origins[0].timestamp()), stream.index((origins[-1] + step).timestamp())
    )
    y = stream.y[tested]

    def run(scheme: Scheme, gamma: float) -> tuple[tuple[Step, ...], FloatArray]:
        steps = replay(
            stream,
            scheme,
            [o.timestamp() for o in origins],
            step_seconds=step.total_seconds(),
            label_gap_seconds=gap.total_seconds(),
            calibration=(cal_start.timestamp(), cal_end.timestamp()),
            alpha_dispute=cfg.alpha_dispute,
            alpha_clean=cfg.alpha_clean,
            gamma=gamma,
        )
        queued = np.concatenate([s.sets.has_dispute for s in steps])
        costs = review_queue_row_costs(queued, y, amounts[tested], cfg.costs, cfg.desk)
        return steps, costs

    _, static_costs = run(Scheme.STATIC, cfg.gamma)

    def summarise(scheme: Scheme, gamma: float) -> SchemeResult:
        steps, costs = run(scheme, gamma)
        covered = np.concatenate([s.sets.covers(stream.y[s.rows]) for s in steps])
        queued = np.concatenate([s.sets.has_dispute for s in steps])
        windows = []
        for s in steps:
            truth = stream.y[s.rows]
            hit = s.sets.covers(truth)
            windows.append(
                WindowRow(
                    start=_date(s.origin),
                    n=int(truth.size),
                    disputes=int(truth.sum()),
                    dispute_coverage=coverage_row(
                        "dispute", hit[truth], 1.0 - cfg.alpha_dispute, cfg.level
                    ),
                    clean_coverage=coverage_row(
                        "clean", hit[~truth], 1.0 - cfg.alpha_clean, cfg.level
                    ),
                    queue_share=float(s.sets.has_dispute.mean()),
                    alpha_dispute=s.alpha_dispute,
                    alpha_clean=s.alpha_clean,
                )
            )
        return SchemeResult(
            scheme=scheme,
            gamma=gamma,
            windows=tuple(windows),
            dispute_coverage=coverage_row(
                "dispute", covered[y], 1.0 - cfg.alpha_dispute, cfg.level
            ),
            clean_coverage=coverage_row("clean", covered[~y], 1.0 - cfg.alpha_clean, cfg.level),
            queue_share=float(queued.mean()),
            cost_per_1k=float(1_000.0 * costs.mean()),
            vs_static_per_1k=bootstrap(
                lambda base, mine: float(1_000.0 * (base.mean() - mine.mean())),
                (static_costs, costs),
                n_resamples=cfg.n_resamples,
                level=cfg.level,
                seed=cfg.seed,
                strata=y,
            ),
        )

    feedback = next(
        (i for i, o in enumerate(origins) if stream.index((o - gap).timestamp()) > tested.start),
        None,
    )
    return AdaptiveReport(
        config=cfg,
        train_rows=int(train_mask.sum()),
        train_end=train_end,
        calibration_start=cal_start,
        calibration_end=cal_end,
        origins=tuple(origins),
        results=tuple(summarise(s, cfg.gamma) for s in Scheme),
        sensitivity=tuple(summarise(Scheme.ACI, g) for g in cfg.gammas if g != cfg.gamma),
        first_feedback_window=feedback,
    )
