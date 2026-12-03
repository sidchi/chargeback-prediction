"""Promotion gate: replace the champion only when the challenger demonstrably saves money.

Both models score the same evaluation window, both act on it with the expected-cost rule, and
the gate compares what those decisions would have cost, row by row. A *paired* bootstrap
(resampling charges, not models) gives an interval for the per-1,000-charge saving; the
challenger is promoted only if the interval's **lower** bound clears the configured margin.

Why dollars and not PR-AUC: the champion is retired on business value. A challenger that ranks
slightly better but is worse calibrated can block more good customers under the same rule and
cost money; the cost comparison catches that, PR-AUC does not. PR-AUC is still reported.

Why a lower bound and not a point estimate: a test window holds a few hundred disputes, so two
comparable models trade wins month to month. Promoting on a point estimate would churn the
champion on noise, and every swap invalidates downstream thresholds, dashboards and reviewer
intuition. "Not demonstrably better" keeps the incumbent.

The window must be traffic **neither model trained on**: rows at or after the later of the two
training cutoffs, with mature labels only (an open dispute window means "not yet", not "no").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.evaluation.costs import (
    CostModel,
    expected_cost_decisions,
    row_costs,
)
from chargeback_prediction.modeling import (
    Classifier,
    FeatureMatrix,
    average_precision,
    calibration_bins,
    expected_calibration_error,
    predict_risk,
)
from chargeback_prediction.registry.store import ModelVersion

AMOUNT_FEATURE = "amount_usd"
FloatArray = npt.NDArray[np.float64]


class GateDecision(StrEnum):
    PROMOTE = "promote"
    REJECT = "reject"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True, slots=True)
class GateConfig:
    costs: CostModel = field(default_factory=CostModel)
    min_savings_per_1k: float = 0.0
    """The saving's lower confidence bound must exceed this (dollars per 1,000 charges).

    Zero means "demonstrably not worse than break-even"; set it to the cost of a model swap
    (re-validation, threshold updates, ops retraining) amortised over expected volume.
    """
    level: float = 0.95
    n_resamples: int = DEFAULT_RESAMPLES
    min_disputes: int = 30
    """Below this many disputes in the window the gate refuses to decide either way."""
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must be in (0, 1)")
        if self.n_resamples < 1:
            raise ValueError("n_resamples must be >= 1")
        if self.min_disputes < 1:
            raise ValueError("min_disputes must be >= 1")


@dataclass(frozen=True, slots=True)
class ModelSide:
    """One model's results on the gate window."""

    version: str
    model_id: str
    cost_per_1k: float
    pr_auc: float
    ece: float
    block_rate: float


@dataclass(frozen=True, slots=True)
class GateResult:
    decision: GateDecision
    reason: str
    champion: ModelSide
    challenger: ModelSide
    rows: int
    disputes: int
    window_start: datetime | None
    window_end: datetime | None
    savings_per_1k: Interval | None
    """Champion cost minus challenger cost per 1,000 charges: positive means the challenger
    is cheaper. ``None`` when the gate did not get as far as measuring."""
    pr_auc_difference: Interval | None
    """Challenger minus champion."""
    config: GateConfig = field(repr=False)

    @property
    def passed(self) -> bool:
        return self.decision is GateDecision.PROMOTE

    def to_dict(self) -> dict[str, Any]:
        def interval(i: Interval | None) -> dict[str, float] | None:
            if i is None:
                return None
            return {"estimate": i.estimate, "low": i.low, "high": i.high, "level": i.level}

        def side(s: ModelSide) -> dict[str, Any]:
            return {
                "version": s.version,
                "model_id": s.model_id,
                "cost_per_1k": s.cost_per_1k,
                "pr_auc": s.pr_auc,
                "ece": s.ece,
                "block_rate": s.block_rate,
            }

        return {
            "decision": self.decision.value,
            "reason": self.reason,
            "champion": side(self.champion),
            "challenger": side(self.challenger),
            "rows": self.rows,
            "disputes": self.disputes,
            "window_start": self.window_start.isoformat() if self.window_start else None,
            "window_end": self.window_end.isoformat() if self.window_end else None,
            "savings_per_1k": interval(self.savings_per_1k),
            "pr_auc_difference": interval(self.pr_auc_difference),
            "min_savings_per_1k": self.config.min_savings_per_1k,
            "min_disputes": self.config.min_disputes,
        }

    def render(self) -> str:
        """Plain-text summary for the CLI and CI logs."""
        lines = [
            f"gate window  {self.rows:,} mature charges, {self.disputes:,} disputes"
            + (
                f"  ({self.window_start:%Y-%m-%d} → {self.window_end:%Y-%m-%d})"
                if self.window_start and self.window_end
                else ""
            ),
            "",
            f"{'':<12}{'version':<9}{'model':<22}{'$/1k':>9}{'PR-AUC':>9}{'ECE':>8}{'blocked':>9}",
        ]
        for role, s in (("champion", self.champion), ("challenger", self.challenger)):
            lines.append(
                f"{role:<12}{s.version:<9}{s.model_id:<22}{s.cost_per_1k:>9.2f}"
                f"{s.pr_auc:>9.3f}{s.ece:>8.4f}{s.block_rate:>8.2%}"
            )
        lines.append("")
        if self.savings_per_1k is not None:
            pct = f"{self.savings_per_1k.level:.0%}"
            lines.append(f"saving $/1k   {self.savings_per_1k.format('.2f')}  ({pct}, paired)")
        if self.pr_auc_difference is not None:
            lines.append(f"PR-AUC diff   {self.pr_auc_difference.format('+.3f')}")
        lines.append(f"decision      {self.decision.value.upper()}: {self.reason}")
        return "\n".join(lines)


def gate_window(matrix: FeatureMatrix, *versions: ModelVersion) -> FeatureMatrix:
    """Mature rows created at or after the latest training cutoff among ``versions``."""
    start = max(v.window.cutoff for v in versions)
    mask = np.array([t >= start for t in matrix.created_at], dtype=np.bool_) & matrix.mature
    return matrix.subset(mask)


def _side(
    mv: ModelVersion,
    y: npt.NDArray[np.bool_],
    scores: FloatArray,
    blocked: npt.NDArray[np.bool_],
    costs: FloatArray,
) -> ModelSide:
    if y.size == 0:
        nan = float("nan")
        return ModelSide(mv.version, mv.model_id, nan, nan, nan, nan)
    return ModelSide(
        version=mv.version,
        model_id=mv.model_id,
        cost_per_1k=1_000.0 * float(costs.sum()) / y.size,
        pr_auc=average_precision(y, scores) if y.any() else float("nan"),
        ece=expected_calibration_error(calibration_bins(y, scores)),
        block_rate=float(blocked.mean()),
    )


def _savings_per_1k(diff: FloatArray) -> float:
    return 1_000.0 * float(diff.mean())


def _pr_auc_diff(y: npt.NDArray[np.bool_], champ: FloatArray, chall: FloatArray) -> float:
    if not y.any():
        return float("nan")
    return average_precision(y, chall) - average_precision(y, champ)


def evaluate_promotion(
    champion: tuple[ModelVersion, Classifier],
    challenger: tuple[ModelVersion, Classifier],
    matrix: FeatureMatrix,
    config: GateConfig | None = None,
) -> GateResult:
    """Score both models on the post-training window and decide whether to promote.

    ``matrix`` may be the full feature table: rows either model could have trained on, and
    rows whose labels are not final yet, are filtered out by :func:`gate_window`.
    """
    cfg = config or GateConfig()
    champ_mv, champ_model = champion
    chall_mv, chall_model = challenger
    window = gate_window(matrix, champ_mv, chall_mv)
    y = window.y
    disputes = int(y.sum())
    if AMOUNT_FEATURE not in window.feature_names:
        raise ValueError(f"feature matrix has no {AMOUNT_FEATURE!r} column")
    amounts = window.X[:, window.feature_names.index(AMOUNT_FEATURE)].astype(np.float64)

    scores: dict[str, FloatArray] = {}
    decisions: dict[str, npt.NDArray[np.bool_]] = {}
    costs: dict[str, FloatArray] = {}
    for name, model in (("champ", champ_model), ("chall", chall_model)):
        s = predict_risk(model, window.X) if len(window) else np.empty(0, dtype=np.float64)
        b = expected_cost_decisions(s, amounts, cfg.costs)
        scores[name], decisions[name] = s, b
        costs[name] = (
            row_costs(y, amounts, b, cfg.costs) if len(window) else np.empty(0, dtype=np.float64)
        )
    champ_side = _side(champ_mv, y, scores["champ"], decisions["champ"], costs["champ"])
    chall_side = _side(chall_mv, y, scores["chall"], decisions["chall"], costs["chall"])

    def result(
        decision: GateDecision,
        reason: str,
        savings: Interval | None = None,
        pr_auc: Interval | None = None,
    ) -> GateResult:
        return GateResult(
            decision=decision,
            reason=reason,
            champion=champ_side,
            challenger=chall_side,
            rows=len(window),
            disputes=disputes,
            window_start=window.created_at[0] if len(window) else None,
            window_end=window.created_at[-1] if len(window) else None,
            savings_per_1k=savings,
            pr_auc_difference=pr_auc,
            config=cfg,
        )

    if champ_mv.sha256 == chall_mv.sha256:
        return result(GateDecision.REJECT, "challenger is the same artifact as the champion")
    if disputes < cfg.min_disputes:
        return result(
            GateDecision.INSUFFICIENT_DATA,
            f"{disputes} matured disputes after the training cutoff; need {cfg.min_disputes}",
        )

    diff = costs["champ"] - costs["chall"]
    savings = bootstrap(
        _savings_per_1k,
        [diff],
        n_resamples=cfg.n_resamples,
        level=cfg.level,
        seed=cfg.seed,
        strata=y,
    )
    pr_auc = bootstrap(
        _pr_auc_diff,
        [y, scores["champ"], scores["chall"]],
        n_resamples=cfg.n_resamples,
        level=cfg.level,
        seed=cfg.seed,
        strata=y,
    )
    floor = cfg.min_savings_per_1k
    if savings.low > floor:
        reason = f"saving lower bound ${savings.low:,.2f}/1k clears the ${floor:,.2f}/1k margin"
        return result(GateDecision.PROMOTE, reason, savings, pr_auc)
    reason = (
        f"saving lower bound ${savings.low:,.2f}/1k does not clear the ${floor:,.2f}/1k margin;"
        " keeping the champion"
    )
    return result(GateDecision.REJECT, reason, savings, pr_auc)
