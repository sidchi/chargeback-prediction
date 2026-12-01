"""Benchmark the baseline models on the public Kaggle chargeback dataset.

Same models, metrics and cost model as the synthetic pipeline, on real (truncated, single
merchant) transactions. The point is an external sanity check: do the modelling choices made
on synthetic data (calibrated, un-reweighted models; cost-based decisions; bootstrap
intervals) hold up on data nobody here generated?

Protocol, fixed before looking at test results:

* **Time split.** The last ``test_days`` days are the test window; everything before trains.
  A random split would let a card's later transactions inform its earlier ones.
  ``label_gap_days`` drops that many days before the test window from training, for charges
  whose chargebacks would not have arrived yet in production (the synthetic pipeline uses
  120 days; a 30-day dataset can't afford that, so the default is 0 and the report says so).
* **Three models.** A logistic regression on the amount alone (what you get without any
  history), and the repository's logistic regression and gradient-boosting baselines on every
  feature. Hyper-parameters are the synthetic pipeline's, untouched.
* **Issuer risk without leakage.** The BIN chargeback rate is fitted on training rows only.
  Training rows get out-of-fold rates (each fold's rate comes from the other folds), so the
  model can't learn to trust a feature that was computed from its own label.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import numpy.typing as npt
from sklearn.inspection import permutation_importance

from chargeback_prediction.benchmark.features import (
    BEHAVIOUR_FEATURES,
    BIN_RISK_FEATURE,
    BehaviourMatrix,
    build_behaviour_features,
    fit_bin_risk,
)
from chargeback_prediction.benchmark.kaggle import CardTransaction
from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.evaluation.costs import (
    CostModel,
    PolicyKind,
    PolicyOutcome,
    expected_cost_decisions,
    policy_outcome,
)
from chargeback_prediction.modeling import (
    ModelEvaluation,
    ModelKind,
    average_precision,
    build_model,
    evaluate,
    predict_risk,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

FEATURE_NAMES: tuple[str, ...] = (*BEHAVIOUR_FEATURES, BIN_RISK_FEATURE)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    test_days: int = 7
    """Length of the test window at the end of the data."""
    label_gap_days: int = 0
    """Days before the test window left out of training (labels not yet arrived)."""
    bin_risk_folds: int = 5
    bin_risk_strength: float = 20.0
    n_resamples: int = DEFAULT_RESAMPLES
    seed: int = 0
    costs: CostModel = field(default_factory=CostModel)

    def __post_init__(self) -> None:
        if self.test_days < 1:
            raise ValueError("test_days must be >= 1")
        if self.label_gap_days < 0:
            raise ValueError("label_gap_days must be >= 0")
        if self.bin_risk_folds < 2:
            raise ValueError("bin_risk_folds must be >= 2")
        if self.n_resamples < 1:
            raise ValueError("n_resamples must be >= 1")


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    transactions: int
    cards: int
    chargebacks: int
    first: datetime
    last: datetime
    cards_with_chargeback: int
    chargebacks_on_repeat_cards: int
    """Chargebacks on cards that received more than one: how clustered fraud is by card."""

    @property
    def chargeback_rate(self) -> float:
        return self.chargebacks / self.transactions


@dataclass(frozen=True, slots=True)
class ModelResult:
    name: str
    kind: ModelKind
    feature_names: tuple[str, ...]
    evaluation: ModelEvaluation
    pr_auc: Interval
    expected_cost: PolicyOutcome
    importance: tuple[tuple[str, float], ...]
    """Permutation importance on the test window (drop in PR-AUC), largest first."""


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    config: BenchmarkConfig
    summary: DatasetSummary
    split_at: datetime
    train_end: datetime
    """Training uses rows before this; equal to ``split_at`` without a label gap."""
    train_rows: int
    train_chargebacks: int
    test_rows: int
    test_chargebacks: int
    test_chargebacks_without_history: int
    """Test chargebacks on a card's first transaction: invisible to every card-history feature."""
    models: tuple[ModelResult, ...]
    approve_all: PolicyOutcome
    perfect: PolicyOutcome
    pr_auc_gain: Interval
    """Paired bootstrap of best-model PR-AUC minus the amount-only model's."""

    @property
    def test_base_rate(self) -> float:
        return self.test_chargebacks / self.test_rows

    @property
    def best(self) -> ModelResult:
        return max(self.models[1:], key=lambda m: m.evaluation.pr_auc)

    @property
    def amount_only(self) -> ModelResult:
        return self.models[0]


def summarise(transactions: Sequence[CardTransaction]) -> DatasetSummary:
    per_card: dict[str, int] = {}
    for t in transactions:
        per_card[t.card_key] = per_card.get(t.card_key, 0) + int(t.chargeback)
    return DatasetSummary(
        transactions=len(transactions),
        cards=len(per_card),
        chargebacks=sum(per_card.values()),
        first=transactions[0].created_at,
        last=transactions[-1].created_at,
        cards_with_chargeback=sum(1 for c in per_card.values() if c > 0),
        chargebacks_on_repeat_cards=sum(c for c in per_card.values() if c > 1),
    )


def _bin_risk_column(
    bins: Sequence[str], y: BoolArray, train: BoolArray, cfg: BenchmarkConfig
) -> FloatArray:
    """Out-of-fold BIN rates for training rows; full-training-window rates for test rows."""
    out = np.empty(len(bins), dtype=np.float64)
    bins_arr = np.asarray(bins, dtype=object)
    train_idx = np.flatnonzero(train)
    folds = np.random.default_rng(cfg.seed).integers(0, cfg.bin_risk_folds, train_idx.size)
    for f in range(cfg.bin_risk_folds):
        held, rest = train_idx[folds == f], train_idx[folds != f]
        if held.size == 0:
            continue
        risk = fit_bin_risk(list(bins_arr[rest]), y[rest], strength=cfg.bin_risk_strength)
        out[held] = risk.transform(list(bins_arr[held]))
    test_idx = np.flatnonzero(~train)  # test rows, and any label-gap rows (never used)
    full = fit_bin_risk(list(bins_arr[train_idx]), y[train_idx], strength=cfg.bin_risk_strength)
    out[test_idx] = full.transform(list(bins_arr[test_idx]))
    return out


def design_matrix(behaviour: BehaviourMatrix, train: BoolArray, cfg: BenchmarkConfig) -> FloatArray:
    """Behaviour features plus the leakage-safe BIN risk column."""
    risk = _bin_risk_column(behaviour.bins, behaviour.y, train, cfg)
    return np.column_stack([behaviour.X, risk])


def _fit_and_score(
    name: str,
    kind: ModelKind,
    columns: Sequence[str],
    X: FloatArray,
    y: BoolArray,
    amounts: FloatArray,
    train: BoolArray,
    test: BoolArray,
    cfg: BenchmarkConfig,
) -> ModelResult:
    idx = [FEATURE_NAMES.index(c) for c in columns]
    x_train, x_test = X[train][:, idx], X[test][:, idx]
    y_train, y_test = y[train], y[test]
    model = build_model(kind, seed=cfg.seed).fit(x_train, y_train)
    scores = predict_risk(model, x_test)
    evaluation = evaluate(kind, y_test, scores)
    pr_auc = bootstrap(
        average_precision,
        [y_test, scores],
        n_resamples=cfg.n_resamples,
        seed=cfg.seed,
        strata=y_test,
    )
    blocked = expected_cost_decisions(scores, amounts[test], cfg.costs)
    outcome = policy_outcome(PolicyKind.EXPECTED_COST, y_test, amounts[test], blocked, cfg.costs)
    importance: tuple[tuple[str, float], ...] = ()
    if len(columns) > 1:
        result = permutation_importance(
            model,
            x_test,
            y_test,
            scoring="average_precision",
            n_repeats=5,
            random_state=cfg.seed,
        )
        ranked = sorted(
            zip(columns, result.importances_mean, strict=True), key=lambda p: -float(p[1])
        )
        importance = tuple((c, float(v)) for c, v in ranked)
    return ModelResult(name, kind, tuple(columns), evaluation, pr_auc, outcome, importance)


def run_benchmark(
    transactions: Sequence[CardTransaction], config: BenchmarkConfig | None = None
) -> BenchmarkReport:
    """Split by time, fit the three models, and evaluate them on the test window."""
    cfg = config or BenchmarkConfig()
    if not transactions:
        raise ValueError("no transactions")
    behaviour = build_behaviour_features(transactions)
    last_day = transactions[-1].created_at.replace(hour=0, minute=0, second=0, microsecond=0)
    split_at = last_day - timedelta(days=cfg.test_days - 1)
    train_end = split_at - timedelta(days=cfg.label_gap_days)
    train = np.asarray([t < train_end for t in behaviour.created_at], dtype=np.bool_)
    test = np.asarray([t >= split_at for t in behaviour.created_at], dtype=np.bool_)
    y = behaviour.y
    for name, mask in (("training", train), ("test", test)):
        if not mask.any() or not y[mask].any() or y[mask].all():
            raise ValueError(
                f"the {name} window needs both chargebacks and non-chargebacks; "
                "try a different --test-days"
            )

    X = design_matrix(behaviour, train, cfg)
    amounts = behaviour.amounts
    models = (
        _fit_and_score(
            "Amount only (logistic regression)",
            ModelKind.LOGREG,
            ("amount",),
            X,
            y,
            amounts,
            train,
            test,
            cfg,
        ),
        *(
            _fit_and_score(kind.label, kind, FEATURE_NAMES, X, y, amounts, train, test, cfg)
            for kind in (ModelKind.LOGREG, ModelKind.GBM)
        ),
    )
    y_test, a_test = y[test], amounts[test]
    approve_all = policy_outcome(
        PolicyKind.APPROVE_ALL, y_test, a_test, np.zeros_like(y_test), cfg.costs
    )
    perfect = policy_outcome(PolicyKind.PERFECT_FORESIGHT, y_test, a_test, y_test, cfg.costs)

    report = BenchmarkReport(
        config=cfg,
        summary=summarise(transactions),
        split_at=split_at,
        train_end=train_end,
        train_rows=int(train.sum()),
        train_chargebacks=int(y[train].sum()),
        test_rows=int(test.sum()),
        test_chargebacks=int(y_test.sum()),
        test_chargebacks_without_history=int(
            (
                y_test & (behaviour.X[test, BEHAVIOUR_FEATURES.index("card_prior_txns_all")] == 0)
            ).sum()
        ),
        models=models,
        approve_all=approve_all,
        perfect=perfect,
        pr_auc_gain=Interval(float("nan"), float("nan"), float("nan"), 0.95),
    )
    best, base = report.best.evaluation.scores, report.amount_only.evaluation.scores
    gain = bootstrap(
        lambda yy, s1, s0: average_precision(yy, s1) - average_precision(yy, s0),
        [y_test, best, base],
        n_resamples=cfg.n_resamples,
        seed=cfg.seed,
        strata=y_test,
    )
    return BenchmarkReport(
        **{f: getattr(report, f) for f in report.__dataclass_fields__ if f != "pr_auc_gain"},
        pr_auc_gain=gain,
    )
