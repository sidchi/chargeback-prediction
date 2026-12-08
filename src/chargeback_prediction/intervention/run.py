"""Fit the intervention policy on the training window and evaluate it on test-window renewals.

Every policy is replayed on the same renewals with the same random draws, so differences are
paired. The comparison that matters is ``intervention`` against ``block_rule``: same score,
same cost model, two extra actions. The rest are reference points: the status quo, each
action applied to everyone, and perfect foresight as a lower bound on cost.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation import CostModel
from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.intervention.effects import (
    ACTIONS,
    DEFAULT_SCENARIOS,
    DISPUTE_DRIVERS,
    Action,
    ResponseModel,
    Scenario,
    default_beliefs,
    default_world,
)
from chargeback_prediction.intervention.policy import (
    CategoryMix,
    block_rule_actions,
    cheapest,
    expected_costs,
)
from chargeback_prediction.intervention.simulate import Outcome, Realised, RenewalTruth, realise
from chargeback_prediction.modeling import (
    FeatureMatrix,
    ModelKind,
    TrainConfig,
    predict_risk,
    train_baselines,
)
from chargeback_prediction.synthetic.generator import SyntheticDataset

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
AMOUNT_FEATURE = "amount_usd"
RENEWAL_FEATURE = "is_renewal"


class PolicyName(StrEnum):
    CHARGE_ALL = "charge_all"
    REMIND_ALL = "remind_all"
    STEP_UP_ALL = "step_up_all"
    BLOCK_RULE = "block_rule"
    INTERVENTION = "intervention"
    ORACLE = "perfect_foresight"

    @property
    def label(self) -> str:
        return _POLICY_LABELS[self]


_POLICY_LABELS = {
    PolicyName.CHARGE_ALL: "Charge every renewal (status quo)",
    PolicyName.REMIND_ALL: "Remind everyone",
    PolicyName.STEP_UP_ALL: "Step-up everyone",
    PolicyName.BLOCK_RULE: "Charge or skip (cbp evaluate rule)",
    PolicyName.INTERVENTION: "Intervention policy (four actions)",
    PolicyName.ORACLE: "Perfect foresight (lower bound)",
}


@dataclass(frozen=True, slots=True)
class InterventionConfig:
    model: ModelKind = ModelKind.LOGREG
    costs: CostModel = field(default_factory=CostModel)
    world: ResponseModel | None = None
    """Ground-truth responses for the simulator; ``None`` uses :func:`default_world`."""
    beliefs: ResponseModel | None = None
    """Planner's responses; ``None`` uses :func:`default_beliefs`."""
    mix_bins: int = 3
    prior_strength: float = 5.0
    scenarios: tuple[Scenario, ...] = DEFAULT_SCENARIOS
    n_resamples: int = DEFAULT_RESAMPLES
    level: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_resamples < 1:
            raise ValueError("n_resamples must be >= 1")
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must be in (0, 1)")

    def resolved_world(self) -> ResponseModel:
        return self.world or default_world(self.costs)

    def resolved_beliefs(self) -> ResponseModel:
        return self.beliefs or default_beliefs(self.costs)


@dataclass(frozen=True, slots=True)
class PolicyResult:
    name: PolicyName
    realised: Realised = field(repr=False)
    savings_per_1k: Interval
    """Versus charging every renewal, dollars per 1,000 renewals (paired bootstrap)."""

    @property
    def total_cost(self) -> float:
        return self.realised.total_cost

    def cost_per_1k(self) -> float:
        return 1_000.0 * self.total_cost / self.realised.costs.size

    def dispute_ratio(self) -> float:
        """Disputes (including liability-shifted ones) per completed charge."""
        c = self.realised.outcome_counts()
        filed = c[Outcome.DISPUTED] + c[Outcome.SHIFTED]
        charged = c[Outcome.PAID] + filed
        return filed / charged if charged else 0.0


@dataclass(frozen=True, slots=True)
class DriverRow:
    """How the intervention policy treated one hidden driver."""

    driver: str
    n: int
    actions: Mapping[str, int]
    avoided: int


@dataclass(frozen=True, slots=True)
class PricePointRow:
    """Calibration of test renewals at one price: mean score vs. observed dispute rate."""

    amount_usd: float
    n: int
    predicted: float
    observed: float
    n_train: int
    """Training-window renewals at this price; 0 means the model never saw one."""


@dataclass(frozen=True, slots=True)
class ScenarioRow:
    scenario: Scenario
    intervention: Interval
    block_rule: float
    oracle: float
    """All three: savings per 1,000 renewals vs. charging everyone, under the perturbed world."""

    @property
    def edge(self) -> float:
        """Four actions vs. charge-or-skip, per 1,000 renewals."""
        return self.intervention.estimate - self.block_rule


@dataclass(frozen=True, slots=True)
class InterventionReport:
    config: InterventionConfig
    n_train_renewals: int
    n_test_renewals: int
    test_disputes: int
    mix: CategoryMix
    probabilities: FloatArray = field(repr=False)
    amounts: FloatArray = field(repr=False)
    truth: RenewalTruth = field(repr=False)
    price_points: tuple[PricePointRow, ...]
    policies: Mapping[PolicyName, PolicyResult]
    vs_block_rule: Interval
    """Intervention policy's saving over the charge-or-skip rule, per 1,000 renewals."""
    drivers: tuple[DriverRow, ...]
    scenarios: tuple[ScenarioRow, ...]

    def __getitem__(self, name: PolicyName) -> PolicyResult:
        return self.policies[name]

    @property
    def intervention(self) -> PolicyResult:
        return self.policies[PolicyName.INTERVENTION]

    def oracle_capture(self) -> float:
        """Share of the perfect-foresight saving the intervention policy achieves."""
        best = self.policies[PolicyName.ORACLE].savings_per_1k.estimate
        return self.intervention.savings_per_1k.estimate / best if best > 0 else float("nan")

    def headline(self) -> str:
        s, d = self.intervention.savings_per_1k, self.vs_block_rule
        b = self.policies[PolicyName.BLOCK_RULE].savings_per_1k.estimate
        return (
            f"The intervention policy saves {_money(s.estimate)} per 1,000 renewals vs. charging "
            f"everyone (95% CI {_money(s.low)} to {_money(s.high)}), against {_money(b)} for "
            f"charge-or-skip on the same score: {_signed(d.estimate)} from the extra actions "
            f"({_signed(d.low)} to {_signed(d.high)}), {self.oracle_capture():.0%} of the "
            "perfect-foresight saving."
        )

    def caveats(self) -> tuple[str, ...]:
        notes = [
            "Action effects are assumptions, not measurements; the scenario table shows how "
            "the fixed policy fares when they are wrong.",
        ]
        if self.test_disputes < 200:
            notes.append(
                f"Only {self.test_disputes} disputed renewals in the test window, so intervals "
                "are wide. Generate more customers for tighter estimates."
            )
        unseen = [f"${r.amount_usd:,.2f}" for r in self.price_points if r.n_train == 0]
        if unseen:
            notes.append(
                f"No training-window renewal at {', '.join(unseen)}: the model has never seen "
                "these plans renew (an annual plan first renews after a year, and the label gap "
                "adds four months). Their scores are extrapolated; use a longer history."
            )
        return tuple(notes)


def _money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def _signed(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.0f}"


def _savings_per_1k(base: FloatArray, policy: FloatArray) -> float:
    return float(1_000.0 * np.mean(base - policy))


def _column(matrix: FeatureMatrix, name: str) -> FloatArray:
    if name not in matrix.feature_names:
        raise ValueError(f"feature matrix has no {name!r} column")
    return np.asarray(matrix.X[:, matrix.feature_names.index(name)], dtype=np.float64)


def _renewals(matrix: FeatureMatrix) -> FeatureMatrix:
    return matrix.subset(_column(matrix, RENEWAL_FEATURE) == 1)


def run_intervention(
    matrix: FeatureMatrix,
    dataset: SyntheticDataset,
    categories: Mapping[str, str],
    config: InterventionConfig | None = None,
) -> InterventionReport:
    """Train the scorer, fit the policy on training renewals and evaluate it on test renewals.

    Args:
        matrix: The feature matrix (``cbp features``).
        dataset: The raw dataset the matrix was built from. Its hidden labels drive the
            counterfactual simulation only; the policy never sees them.
        categories: ``transaction_id → dispute category`` for disputed rows (observable).
    """
    cfg = config or InterventionConfig()
    costs, world, beliefs = cfg.costs, cfg.resolved_world(), cfg.resolved_beliefs()
    baseline = train_baselines(matrix, TrainConfig(models=(cfg.model,), seed=cfg.seed))
    model = baseline.models[cfg.model]

    # Fit the category mix on disputed training-window renewals.
    train = _renewals(baseline.split.train)
    if not train.y.any():
        raise ValueError("no disputed renewals in the training window; use a larger dataset")
    disputed = train.subset(train.y)
    try:
        mix_categories = [categories[t] for t in disputed.transaction_ids]
    except KeyError as exc:
        raise ValueError(f"no dispute category for disputed transaction {exc}") from None
    mix = CategoryMix.fit(
        predict_risk(model, disputed.X),
        mix_categories,
        n_bins=cfg.mix_bins,
        prior_strength=cfg.prior_strength,
    )

    # Evaluate on test-window renewals.
    test = _renewals(baseline.split.test)
    if len(test) == 0:
        raise ValueError("no renewals in the test window")
    p = predict_risk(model, test.X)
    amounts = _column(test, AMOUNT_FEATURE)
    truth = RenewalTruth.from_dataset(dataset, test.transaction_ids)
    y = truth.disputed
    if not np.array_equal(y, test.y):
        raise ValueError("dataset disputes don't match the feature table's labels")
    n = len(test)
    u = np.random.default_rng(cfg.seed).random(n)

    def oracle(w: ResponseModel) -> IntArray:
        segments = truth.oracle_segments()
        return cheapest(expected_costs(w, y.astype(np.float64), amounts, segments, costs))

    actions: dict[PolicyName, IntArray] = {
        PolicyName.CHARGE_ALL: np.full(n, ACTIONS.index(Action.CHARGE), dtype=np.int64),
        PolicyName.REMIND_ALL: np.full(n, ACTIONS.index(Action.REMIND), dtype=np.int64),
        PolicyName.STEP_UP_ALL: np.full(n, ACTIONS.index(Action.STEP_UP), dtype=np.int64),
        PolicyName.BLOCK_RULE: block_rule_actions(p, amounts, costs),
        PolicyName.INTERVENTION: cheapest(
            expected_costs(beliefs, p, amounts, mix.segments(p), costs)
        ),
        PolicyName.ORACLE: oracle(world),
    }

    def boot(base: FloatArray, other: FloatArray) -> Interval:
        return bootstrap(
            _savings_per_1k,
            (base, other),
            n_resamples=cfg.n_resamples,
            level=cfg.level,
            seed=cfg.seed,
            strata=y,
        )

    realised = {k: realise(world, a, truth, amounts, u, costs) for k, a in actions.items()}
    base = realised[PolicyName.CHARGE_ALL].costs
    policies = {
        k: PolicyResult(name=k, realised=r, savings_per_1k=boot(base, r.costs))
        for k, r in realised.items()
    }

    def cost(w: ResponseModel, a: IntArray) -> FloatArray:
        return realise(w, a, truth, amounts, u, costs).costs

    scenarios = []
    for s in cfg.scenarios:
        w = s.apply(world)
        s_base = cost(w, actions[PolicyName.CHARGE_ALL])
        scenarios.append(
            ScenarioRow(
                scenario=s,
                intervention=boot(s_base, cost(w, actions[PolicyName.INTERVENTION])),
                block_rule=_savings_per_1k(s_base, cost(w, actions[PolicyName.BLOCK_RULE])),
                oracle=_savings_per_1k(s_base, cost(w, oracle(w))),
            )
        )

    return InterventionReport(
        config=cfg,
        n_train_renewals=len(train),
        n_test_renewals=n,
        test_disputes=int(y.sum()),
        mix=mix,
        probabilities=p,
        amounts=amounts,
        truth=truth,
        price_points=_price_points(amounts, p, y, _column(train, AMOUNT_FEATURE)),
        policies=policies,
        vs_block_rule=boot(
            realised[PolicyName.BLOCK_RULE].costs, realised[PolicyName.INTERVENTION].costs
        ),
        drivers=_driver_rows(truth, realised[PolicyName.INTERVENTION]),
        scenarios=tuple(scenarios),
    )


def _driver_rows(truth: RenewalTruth, chosen: Realised) -> tuple[DriverRow, ...]:
    rows = []
    for d in DISPUTE_DRIVERS:
        idx = [i for i, dd in enumerate(truth.drivers) if dd is d]
        if not idx:
            continue
        counts = np.bincount(chosen.actions[idx], minlength=len(ACTIONS))
        rows.append(
            DriverRow(
                driver=str(d),
                n=len(idx),
                actions={str(a): int(c) for a, c in zip(ACTIONS, counts, strict=True)},
                avoided=sum(1 for i in idx if chosen.outcomes[i] is Outcome.AVOIDED),
            )
        )
    return tuple(rows)


MAX_PRICE_POINTS = 12


def _price_points(
    amounts: FloatArray,
    probabilities: FloatArray,
    y: npt.NDArray[np.bool_],
    train_amounts: FloatArray,
) -> tuple[PricePointRow, ...]:
    """Calibration per renewal price (subscription prices are a handful of fixed points).

    Empty when amounts are not a handful of price points.
    """
    prices = np.unique(np.round(amounts, 2))
    if prices.size > MAX_PRICE_POINTS:
        return ()
    rows = []
    for price in prices:
        m = np.isclose(amounts, price)
        rows.append(
            PricePointRow(
                amount_usd=float(price),
                n=int(m.sum()),
                predicted=float(probabilities[m].mean()),
                observed=float(y[m].mean()),
                n_train=int(np.isclose(train_amounts, price).sum()),
            )
        )
    return tuple(rows)


SCORE_BANDS: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
"""Score band edges for :func:`action_shares_by_score`. Most renewals score under 1%, so the
bands are roughly logarithmic: equal-count deciles would put every intervention in one bin."""


@dataclass(frozen=True, slots=True)
class ActionShares:
    labels: tuple[str, ...]
    counts: npt.NDArray[np.int64]
    """Renewals per band."""
    shares: FloatArray
    """``(bands, len(ACTIONS))``; rows sum to 1 (0 for an empty band)."""


def action_shares_by_score(
    report: InterventionReport, edges: Sequence[float] = SCORE_BANDS
) -> ActionShares:
    """Share of each action the intervention policy chose, per score band of test renewals."""
    e = np.asarray(edges, dtype=np.float64)
    if e.size < 2 or (np.diff(e) <= 0).any():
        raise ValueError("edges must be increasing with at least two values")
    p = report.probabilities
    bands = np.clip(np.searchsorted(e, p, side="right") - 1, 0, e.size - 2)
    acts = report.intervention.realised.actions
    counts = np.bincount(bands, minlength=e.size - 1).astype(np.int64)
    shares = np.zeros((e.size - 1, len(ACTIONS)))
    for b in np.flatnonzero(counts):
        shares[b] = np.bincount(acts[bands == b], minlength=len(ACTIONS)) / counts[b]
    labels = tuple(f"{_pct_label(lo)}–{_pct_label(hi)}" for lo, hi in pairwise(e.tolist()))
    return ActionShares(labels=labels, counts=counts, shares=shares)


def _pct_label(x: float) -> str:
    return f"{x * 100:g}%"
