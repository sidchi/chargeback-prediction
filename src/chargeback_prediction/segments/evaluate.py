"""PR-AUC, calibration and cost per segment, with uncertainty and a multiplicity correction.

An aggregate metric is a traffic-weighted average, so a model can look healthy while being
useless or miscalibrated for one card network or one plan. Slicing finds that, and also
manufactures it: with fifteen segments and a hundred-odd disputes, *some* segment will look bad
by chance. Three rules keep the report honest:

* every point estimate carries a bootstrap interval, and ranking metrics are withheld below a
  minimum number of disputes;
* PR-AUC is compared across segments as **lift over the segment's own base rate**, because a
  random scorer's PR-AUC *is* the base rate;
* "miscalibrated" is only said after an exact test survives a Holm correction over every
  segment tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation.bootstrap import Interval, bootstrap
from chargeback_prediction.evaluation.costs import CostModel
from chargeback_prediction.evaluation.run import (
    AMOUNT_FEATURE,
    EvaluationReport,
    expected_cost_savings_per_1k,
)
from chargeback_prediction.modeling import ModelKind, average_precision
from chargeback_prediction.segments.labels import Dimension, SegmentLabels, ordered_values
from chargeback_prediction.segments.stats import calibration_p_value, holm_adjust


@dataclass(frozen=True, slots=True)
class SegmentConfig:
    min_disputes: int = 15
    """Disputes a segment needs before PR-AUC and lift are reported."""
    min_rows: int = 200
    """Charges a segment needs before its saving per 1k charges is reported."""
    alpha: float = 0.05
    """Family-wise error rate for calling a segment miscalibrated."""
    n_resamples: int = 1_000
    level: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        if self.min_disputes < 1 or self.min_rows < 1:
            raise ValueError("minimum support must be >= 1")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class SegmentResult:
    dimension: Dimension
    value: str
    rows: int
    disputes: int
    expected: float
    """Sum of predicted probabilities: the disputes the model expected."""
    p_value: float
    adjusted_p: float
    pr_auc: Interval | None
    lift: Interval | None
    """PR-AUC divided by the segment's base rate; 1.0 is a random ranking."""
    savings_per_1k: Interval | None

    @property
    def base_rate(self) -> float:
        return self.disputes / self.rows

    @property
    def observed_to_expected(self) -> float:
        return self.disputes / self.expected if self.expected else float("nan")


@dataclass(frozen=True, slots=True)
class SegmentReport:
    kind: ModelKind
    config: SegmentConfig
    rows: int
    disputes: int
    segments: tuple[SegmentResult, ...]

    def of(self, dimension: Dimension) -> tuple[SegmentResult, ...]:
        return tuple(s for s in self.segments if s.dimension is dimension)

    def miscalibrated(self) -> tuple[SegmentResult, ...]:
        """Segments whose dispute count rejects calibration after the Holm correction."""
        flagged = (s for s in self.segments if s.adjusted_p < self.config.alpha)
        return tuple(sorted(flagged, key=lambda s: s.adjusted_p))

    def worst_calibrated(self) -> SegmentResult:
        return min(self.segments, key=lambda s: (s.adjusted_p, s.p_value))

    def weakest_ranking(self) -> SegmentResult | None:
        judged = [(s.lift.estimate, s) for s in self.segments if s.lift is not None]
        return min(judged, key=lambda t: t[0])[1] if judged else None

    def lowest_saving(self) -> SegmentResult | None:
        judged = [
            (s.savings_per_1k.estimate, s) for s in self.segments if s.savings_per_1k is not None
        ]
        return min(judged, key=lambda t: t[0])[1] if judged else None


def _ap_and_lift(
    y: npt.NDArray[np.bool_], scores: npt.NDArray[np.float64], cfg: SegmentConfig
) -> tuple[Interval, Interval]:
    ap = bootstrap(
        average_precision,
        (y, scores),
        n_resamples=cfg.n_resamples,
        level=cfg.level,
        seed=cfg.seed,
        strata=y,
    )
    # Stratified resampling holds the segment's base rate fixed, so lift is a rescaling.
    rate = float(y.mean())
    return ap, Interval(ap.estimate / rate, ap.low / rate, ap.high / rate, ap.level)


def evaluate_segments(
    y: npt.NDArray[np.bool_],
    scores: npt.NDArray[np.float64],
    amounts: npt.NDArray[np.float64],
    transaction_ids: tuple[str, ...],
    labels: SegmentLabels,
    *,
    kind: ModelKind,
    costs: CostModel,
    config: SegmentConfig | None = None,
) -> SegmentReport:
    """Slice one model's scores on a labelled window by every :class:`Dimension`."""
    cfg = config or SegmentConfig()
    if not (y.shape == scores.shape == amounts.shape == (len(transaction_ids),)):
        raise ValueError("labels, scores, amounts and ids must have one entry per charge")
    if y.size == 0:
        raise ValueError("need at least one charge")

    cells: list[tuple[Dimension, str, npt.NDArray[np.bool_]]] = []
    for dim in Dimension:
        column = labels.column(dim, transaction_ids)
        cells += [(dim, v, column == v) for v in ordered_values(dim, column)]

    raw_p = [calibration_p_value(int(y[m].sum()), scores[m]) for _, _, m in cells]
    adjusted = holm_adjust(raw_p)
    results: list[SegmentResult] = []
    for (dim, value, m), p, adj in zip(cells, raw_p, adjusted, strict=True):
        ys, ss = y[m], scores[m]
        disputes = int(ys.sum())
        ap = lift = savings = None
        if disputes >= cfg.min_disputes and disputes < ys.size:
            ap, lift = _ap_and_lift(ys, ss, cfg)
        if ys.size >= cfg.min_rows:
            savings = bootstrap(
                partial(expected_cost_savings_per_1k, costs=costs),
                (ys, amounts[m], ss),
                n_resamples=cfg.n_resamples,
                level=cfg.level,
                seed=cfg.seed,
                strata=ys,
            )
        results.append(
            SegmentResult(
                dimension=dim,
                value=value,
                rows=int(ys.size),
                disputes=disputes,
                expected=float(ss.sum()),
                p_value=p,
                adjusted_p=adj,
                pr_auc=ap,
                lift=lift,
                savings_per_1k=savings,
            )
        )
    return SegmentReport(
        kind=kind, config=cfg, rows=int(y.size), disputes=int(y.sum()), segments=tuple(results)
    )


def segments_for_evaluation(
    report: EvaluationReport, labels: SegmentLabels, config: SegmentConfig | None = None
) -> SegmentReport:
    """Segment the recommended model's test-window scores from a ``cbp evaluate`` run."""
    test = report.baseline.split.test
    model = report.recommended()
    cfg = config or SegmentConfig(
        n_resamples=report.config.n_resamples, level=report.config.level, seed=report.config.seed
    )
    return evaluate_segments(
        test.y,
        model.ranking.scores,
        test.X[:, test.feature_names.index(AMOUNT_FEATURE)].astype(np.float64),
        test.transaction_ids,
        labels,
        kind=model.kind,
        costs=report.config.costs,
        config=cfg,
    )
