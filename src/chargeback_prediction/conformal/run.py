"""Fit a model, calibrate prediction sets on a later window, and test them on the newest one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import numpy.typing as npt

from chargeback_prediction.conformal.predictor import Band, ConformalPredictor, conformal_quantile
from chargeback_prediction.conformal.split import ConformalSplit, conformal_split
from chargeback_prediction.conformal.stats import wilson_interval
from chargeback_prediction.conformal.triage import ReviewDesk, review_queue_row_costs
from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.evaluation.costs import (
    CostModel,
    expected_cost_decisions,
    row_costs,
)
from chargeback_prediction.modeling import FeatureMatrix, ModelKind, build_model, predict_risk
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS

AMOUNT_FEATURE = "amount_usd"
DEFAULT_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)
"""Dispute miss-rates for the coverage / queue-size frontier."""
DEFAULT_REVIEW_COSTS: tuple[float, ...] = (1.0, 3.0, 10.0)
DEFAULT_REVIEW_ACCURACIES: tuple[float, ...] = (0.8, 0.9, 1.0)


@dataclass(frozen=True, slots=True)
class ConformalConfig:
    model: ModelKind = ModelKind.LOGREG
    alpha_dispute: float = 0.10
    """Target share of disputes allowed to fall outside their set (miss rate)."""
    alpha_clean: float = 0.10
    test_fraction: float = 0.25
    calibration_fraction: float = 0.20
    label_gap_days: int = MAX_DISPUTE_WINDOW_DAYS
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    costs: CostModel = field(default_factory=CostModel)
    desk: ReviewDesk = field(default_factory=ReviewDesk)
    review_costs: tuple[float, ...] = DEFAULT_REVIEW_COSTS
    review_accuracies: tuple[float, ...] = DEFAULT_REVIEW_ACCURACIES
    n_resamples: int = DEFAULT_RESAMPLES
    level: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("alpha_dispute", "alpha_clean"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if any(not 0.0 < a < 1.0 for a in self.alphas):
            raise ValueError("alphas must be in (0, 1)")
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class CoverageRow:
    label: str
    n: int
    covered: int
    target: float
    low: float
    high: float

    @property
    def rate(self) -> float:
        return self.covered / self.n if self.n else float("nan")

    @property
    def below_target(self) -> bool:
        """The whole interval sits under the target: a real shortfall, not noise."""
        return self.n > 0 and self.high < self.target


def coverage_row(
    label: str, covered: npt.NDArray[np.bool_], target: float, level: float
) -> CoverageRow:
    low, high = wilson_interval(int(covered.sum()), int(covered.size), level)
    return CoverageRow(label, int(covered.size), int(covered.sum()), target, low, high)


@dataclass(frozen=True, slots=True)
class BandRow:
    band: Band
    n: int
    share: float
    disputes: int

    @property
    def dispute_rate(self) -> float:
        return self.disputes / self.n if self.n else float("nan")


@dataclass(frozen=True, slots=True)
class FrontierRow:
    """One dispute miss-rate α: what the guarantee costs in review volume."""

    alpha: float
    cutoff: float
    """Score at or above which "dispute" is in the set."""
    trivial: bool
    coverage: CoverageRow
    queue_share: float
    """Share of test charges whose set contains "dispute"."""
    queue_precision: float
    naive_cutoff: float
    """Cutoff that captures ``1 − α`` of the *training* disputes' in-sample scores."""
    naive_coverage: CoverageRow
    cost_per_1k: float
    """Cost when every charge with "dispute" in its set goes to the review desk."""
    vs_expected_cost_per_1k: Interval
    """Paired saving over the expected-cost rule; negative means the guarantee costs money."""


@dataclass(frozen=True, slots=True)
class MonthRow:
    month: str
    n: int
    disputes: int
    dispute_coverage: CoverageRow
    clean_coverage: CoverageRow


@dataclass(frozen=True, slots=True)
class PolicyCost:
    label: str
    cost_per_1k: Interval
    saving_vs_approve_all: Interval


@dataclass(frozen=True, slots=True)
class DeskSensitivity:
    review_cost_usd: float
    accuracy: float
    cost_per_1k: float
    vs_expected_cost_per_1k: float
    """Positive when the review queue is cheaper than the expected-cost rule."""


@dataclass(frozen=True, slots=True)
class ConformalReport:
    config: ConformalConfig
    split: ConformalSplit
    predictor: ConformalPredictor
    coverage: tuple[CoverageRow, CoverageRow]
    """Dispute coverage, then clean coverage, on the test window."""
    bands: tuple[BandRow, ...]
    mean_set_size: float
    frontier: tuple[FrontierRow, ...]
    months: tuple[MonthRow, ...]
    control: tuple[CoverageRow, CoverageRow]
    """Dispute and clean coverage when calibration and test rows are shuffled together."""
    policies: tuple[PolicyCost, ...]
    sensitivity: tuple[DeskSensitivity, ...]
    test_dispute_rate: float
    cal_dispute_rate: float

    @property
    def dispute_coverage(self) -> CoverageRow:
        return self.coverage[0]

    @property
    def clean_coverage(self) -> CoverageRow:
        return self.coverage[1]


def _month(ts: datetime) -> str:
    return f"{ts.year:04d}-{ts.month:02d}"


def _naive_cutoff(train_scores: npt.NDArray[np.float64], alpha: float) -> float:
    """The training-set quantile a team would pick without a calibration window."""
    return float(np.quantile(train_scores, alpha, method="lower"))


def run_conformal(matrix: FeatureMatrix, config: ConformalConfig | None = None) -> ConformalReport:
    """Train on the oldest window, calibrate on the next, and evaluate on the newest."""
    cfg = config or ConformalConfig()
    split = conformal_split(
        matrix,
        test_fraction=cfg.test_fraction,
        calibration_fraction=cfg.calibration_fraction,
        label_gap_days=cfg.label_gap_days,
    )
    if AMOUNT_FEATURE not in split.test.feature_names:
        raise ValueError(f"feature matrix has no {AMOUNT_FEATURE!r} column")
    model = build_model(cfg.model, seed=cfg.seed)
    model.fit(split.train.X, split.train.y)
    p_train = predict_risk(model, split.train.X)
    p_cal = predict_risk(model, split.calibration.X)
    p_test = predict_risk(model, split.test.X)
    y = split.test.y
    amounts = split.test.X[:, split.test.feature_names.index(AMOUNT_FEATURE)].astype(np.float64)

    predictor = ConformalPredictor.fit(
        p_cal,
        split.calibration.y,
        alpha_dispute=cfg.alpha_dispute,
        alpha_clean=cfg.alpha_clean,
    )
    sets = predictor.sets(p_test)
    covered = sets.covers(y)
    coverage = (
        coverage_row("dispute", covered[y], 1.0 - cfg.alpha_dispute, cfg.level),
        coverage_row("clean", covered[~y], 1.0 - cfg.alpha_clean, cfg.level),
    )
    band_ids = sets.bands
    bands = tuple(
        BandRow(
            band=b,
            n=int((band_ids == b).sum()),
            share=float((band_ids == b).mean()),
            disputes=int(((band_ids == b) & y).sum()),
        )
        for b in Band
    )

    costs, desk = cfg.costs, cfg.desk
    none = np.zeros(y.size, dtype=np.bool_)
    c_approve = row_costs(y, amounts, none, costs)
    c_rule = row_costs(y, amounts, expected_cost_decisions(p_test, amounts, costs), costs)

    def per_1k(c: npt.NDArray[np.float64]) -> float:
        return float(1_000.0 * c.mean())

    def saving(c: npt.NDArray[np.float64], base: npt.NDArray[np.float64]) -> float:
        return float(1_000.0 * (base.mean() - c.mean()))

    def interval_of(stat: Callable[..., float], *arrays: npt.NDArray[np.float64]) -> Interval:
        return bootstrap(
            stat,
            arrays,
            n_resamples=cfg.n_resamples,
            level=cfg.level,
            seed=cfg.seed,
            strata=y,
        )

    frontier: list[FrontierRow] = []
    for alpha in cfg.alphas:
        q = conformal_quantile(1.0 - p_cal[split.calibration.y], 1.0 - alpha)
        cutoff = max(0.0, 1.0 - q)
        queue = p_test >= cutoff
        naive = _naive_cutoff(p_train[split.train.y], alpha)
        c_queue = review_queue_row_costs(queue, y, amounts, costs, desk)
        frontier.append(
            FrontierRow(
                alpha=alpha,
                cutoff=cutoff,
                trivial=bool(np.isinf(q)),
                coverage=coverage_row("dispute", queue[y], 1.0 - alpha, cfg.level),
                queue_share=float(queue.mean()),
                queue_precision=float(y[queue].mean()) if queue.any() else float("nan"),
                naive_cutoff=naive,
                naive_coverage=coverage_row(
                    "dispute", (p_test >= naive)[y], 1.0 - alpha, cfg.level
                ),
                cost_per_1k=per_1k(c_queue),
                vs_expected_cost_per_1k=interval_of(saving, c_queue, c_rule),
            )
        )

    keys = np.array([_month(t) for t in split.test.created_at])
    months = tuple(
        MonthRow(
            month=key,
            n=int((keys == key).sum()),
            disputes=int(((keys == key) & y).sum()),
            dispute_coverage=coverage_row(
                "dispute", covered[(keys == key) & y], 1.0 - cfg.alpha_dispute, cfg.level
            ),
            clean_coverage=coverage_row(
                "clean", covered[(keys == key) & ~y], 1.0 - cfg.alpha_clean, cfg.level
            ),
        )
        for key in sorted(set(keys.tolist()))
    )

    # Control: shuffle calibration and test rows together. Exchangeability then holds by
    # construction, so any shortfall here would be a bug, and one in the real split is drift.
    pool_p = np.concatenate([p_cal, p_test])
    pool_y = np.concatenate([split.calibration.y, y])
    order = np.random.default_rng(cfg.seed).permutation(pool_y.size)
    half = order[: order.size // 2], order[order.size // 2 :]
    control_predictor = ConformalPredictor.fit(
        pool_p[half[0]],
        pool_y[half[0]],
        alpha_dispute=cfg.alpha_dispute,
        alpha_clean=cfg.alpha_clean,
    )
    control_covered = control_predictor.sets(pool_p[half[1]]).covers(pool_y[half[1]])
    control_y = pool_y[half[1]]
    control = (
        coverage_row("dispute", control_covered[control_y], 1.0 - cfg.alpha_dispute, cfg.level),
        coverage_row("clean", control_covered[~control_y], 1.0 - cfg.alpha_clean, cfg.level),
    )

    default_queue = sets.has_dispute
    c_default = review_queue_row_costs(default_queue, y, amounts, costs, desk)
    policies = tuple(
        PolicyCost(
            label=label,
            cost_per_1k=interval_of(per_1k, c),
            saving_vs_approve_all=interval_of(saving, c, c_approve),
        )
        for label, c in (
            ("Approve everything (no model)", c_approve),
            ("Expected-cost rule (per amount)", c_rule),
            (f"Review queue: dispute in set (α = {cfg.alpha_dispute:g})", c_default),
        )
    )
    sensitivity = tuple(
        DeskSensitivity(
            review_cost_usd=rc,
            accuracy=acc,
            cost_per_1k=per_1k(c),
            vs_expected_cost_per_1k=saving(c, c_rule),
        )
        for rc in cfg.review_costs
        for acc in cfg.review_accuracies
        for c in (review_queue_row_costs(default_queue, y, amounts, costs, ReviewDesk(rc, acc)),)
    )
    return ConformalReport(
        config=cfg,
        split=split,
        predictor=predictor,
        coverage=coverage,
        bands=bands,
        mean_set_size=float(sets.sizes.mean()),
        frontier=tuple(frontier),
        months=months,
        control=control,
        policies=policies,
        sensitivity=sensitivity,
        test_dispute_rate=float(y.mean()),
        cal_dispute_rate=float(split.calibration.y.mean()),
    )
