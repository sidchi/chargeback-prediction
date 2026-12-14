"""End-to-end win-rate evaluation: outcomes, time split, fit, score, price the policies."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from sklearn.metrics import log_loss, roc_auc_score

from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES, Interval, bootstrap
from chargeback_prediction.modeling.metrics import (
    CalibrationBin,
    brier_score,
    calibration_bins,
    expected_calibration_error,
)
from chargeback_prediction.modeling.models import ModelKind
from chargeback_prediction.representment import DEFAULT_RESPONSE_DAYS, assemble_all
from chargeback_prediction.representment.packet import Readiness, ResponsePacket
from chargeback_prediction.synthetic.generator import SyntheticDataset
from chargeback_prediction.winrate.decision import (
    Policy,
    PolicyResult,
    RepresentmentEconomics,
    evaluate_policy,
    fight_mask,
    hindsight_fights,
)
from chargeback_prediction.winrate.model import (
    ReasonCodeBaseline,
    Split,
    WinRateModel,
    constant_baseline,
    time_split,
)
from chargeback_prediction.winrate.outcomes import (
    OutcomeConfig,
    RepresentmentOutcome,
    simulate_outcomes,
)

FloatArray = npt.NDArray[np.float64]
_PER = 1_000
"""Policy values are reported per this many disputes."""


@dataclass(frozen=True, slots=True)
class WinRateConfig:
    model: ModelKind = ModelKind.LOGREG
    test_fraction: float = 0.3
    economics: RepresentmentEconomics = field(default_factory=RepresentmentEconomics)
    outcomes: OutcomeConfig = field(default_factory=OutcomeConfig)
    response_days: int = DEFAULT_RESPONSE_DAYS
    n_resamples: int = DEFAULT_RESAMPLES
    seed: int = 0


@dataclass(frozen=True, slots=True)
class ProbabilityScore:
    """How good a set of win probabilities is against the realised potential outcomes."""

    name: str
    log_loss: float
    brier: float
    auc: float
    ece: float
    mae_vs_truth: float
    """Mean absolute gap to the hidden generating probability (known only because it is
    synthetic)."""


@dataclass(frozen=True, slots=True)
class SegmentRow:
    reason_code: str
    disputes: int
    fought_share: float
    """Share of the *historical* policy's disputes in the segment that it represented."""
    predicted: float
    actual: float
    """Mean potential outcome: the win rate had every dispute in the segment been fought."""


@dataclass(frozen=True, slots=True)
class PolicyRow:
    policy: Policy
    fight_share: float
    wins: int
    value_per_1k: Interval
    """Realised dollars per 1,000 disputes relative to accepting all, with a bootstrap interval."""
    vs_model_per_1k: Interval | None
    """This policy minus the model policy, paired on the same disputes. ``None`` for the model."""


@dataclass(frozen=True, slots=True)
class WinRateReport:
    config: WinRateConfig
    split: Split
    n_disputes: int
    train_rows: int
    test_rows: int
    overall_win_rate: float
    """Potential-outcome win rate on the test window (every dispute fought)."""
    fought_win_rate: float
    """Observed win rate on the historical fights in the training window."""
    represented_by_readiness: dict[Readiness, tuple[int, int]]
    """(represented, total) per readiness over the training window: the positivity check."""
    scores: tuple[ProbabilityScore, ...]
    calibration: tuple[CalibrationBin, ...]
    calibration_fought_only: tuple[CalibrationBin, ...]
    segments: tuple[SegmentRow, ...]
    policies: tuple[PolicyRow, ...]
    coefficients: dict[str, float] | None
    model_fights_vs_adverse: int
    """Disputes with an adverse fact that the model chose to fight (a sanity check)."""


def _score(
    name: str, y: npt.NDArray[np.bool_], p: FloatArray, truth: FloatArray, bins: int
) -> ProbabilityScore:
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return ProbabilityScore(
        name=name,
        log_loss=float(log_loss(y, clipped, labels=[False, True])),
        brier=brier_score(y, p),
        auc=float(roc_auc_score(y, p)) if 0 < y.sum() < y.size else float("nan"),
        ece=expected_calibration_error(calibration_bins(y, p, n_bins=bins)),
        mae_vs_truth=float(np.mean(np.abs(p - truth))),
    )


def run_winrate(dataset: SyntheticDataset, config: WinRateConfig | None = None) -> WinRateReport:
    """Simulate outcomes for a dataset's disputes and evaluate the win-rate model on them.

    Raises:
        ValueError: if the dataset has too few disputes to split and fit.
    """
    cfg = config or WinRateConfig()
    packets = assemble_all(dataset, response_days=cfg.response_days)
    return evaluate(packets, simulate_outcomes(packets, dataset.disputes, cfg.outcomes), cfg)


def evaluate(
    packets: list[ResponsePacket],
    outcomes: dict[str, RepresentmentOutcome],
    config: WinRateConfig | None = None,
) -> WinRateReport:
    cfg = config or WinRateConfig()
    split = time_split(packets, outcomes, test_fraction=cfg.test_fraction)
    train_p = [packets[i] for i in split.train]
    train_o = [outcomes[p.dispute_id] for p in train_p]
    test_p = [packets[i] for i in split.test]
    test_o = [outcomes[p.dispute_id] for p in test_p]

    model = WinRateModel(cfg.model, seed=cfg.seed).fit(train_p, train_o)
    baseline = ReasonCodeBaseline().fit(train_p, train_o)
    p_model = model.predict(test_p)
    p_code = baseline.predict(test_p)
    p_flat = constant_baseline(train_o, len(test_p))

    y = np.array([o.would_win for o in test_o], dtype=np.bool_)
    truth = np.array([o.win_probability for o in test_o], dtype=np.float64)
    amount = np.array([p.amount_cents / 100.0 for p in test_p], dtype=np.float64)
    fought = np.array([o.represented for o in test_o], dtype=np.bool_)
    n_bins = 10
    scores = (
        _score("Win-rate model", y, p_model, truth, n_bins),
        _score("Reason-code win rate", y, p_code, truth, n_bins),
        _score("Overall win rate", y, p_flat, truth, n_bins),
    )

    econ = cfg.economics
    adverse = np.array([bool(p.adverse) for p in test_p], dtype=np.bool_)
    fights: dict[Policy, npt.NDArray[np.bool_]] = {
        Policy.ACCEPT_ALL: np.zeros(len(test_p), dtype=np.bool_),
        Policy.FIGHT_ALL: np.ones(len(test_p), dtype=np.bool_),
        Policy.FIGHT_UNLESS_ADVERSE: ~adverse,
        Policy.REASON_CODE_RATE: fight_mask(p_code, amount, econ),
        Policy.MODEL: fight_mask(p_model, amount, econ),
        Policy.HINDSIGHT: hindsight_fights(y, amount, econ),
    }
    results: dict[Policy, PolicyResult] = {
        k: evaluate_policy(k, v, y, amount, econ) for k, v in fights.items()
    }
    model_net = results[Policy.MODEL].net_usd
    rows: list[PolicyRow] = []
    for policy, res in results.items():
        value = bootstrap(
            lambda a: float(np.mean(a)) * _PER,
            [res.net_usd],
            n_resamples=cfg.n_resamples,
            seed=cfg.seed,
        )
        delta = (
            None
            if policy is Policy.MODEL
            else bootstrap(
                lambda a, b: float(np.mean(a - b)) * _PER,
                [res.net_usd, model_net],
                n_resamples=cfg.n_resamples,
                seed=cfg.seed,
            )
        )
        wins = int((res.fights & y).sum())
        rows.append(PolicyRow(policy, res.fight_share, wins, value, delta))

    segments = tuple(
        SegmentRow(
            code,
            len(idx),
            float(np.mean([test_o[i].represented for i in idx])),
            float(p_model[idx].mean()),
            float(y[idx].mean()),
        )
        for code in sorted({p.reason.key for p in test_p})
        for idx in [[i for i, p in enumerate(test_p) if p.reason.key == code]]
    )

    # Positivity check over everything filed before the cutoff, not only the labelled rows.
    before = [p for p in packets if outcomes[p.dispute_id].filed_at < split.cutoff]
    by_readiness = Counter(p.readiness for p in before)
    represented = Counter(p.readiness for p in before if outcomes[p.dispute_id].represented)

    return WinRateReport(
        config=cfg,
        split=split,
        n_disputes=len(packets),
        train_rows=len(train_p),
        test_rows=len(test_p),
        overall_win_rate=float(y.mean()),
        fought_win_rate=float(np.mean([bool(o.won) for o in train_o])),
        represented_by_readiness={r: (represented[r], by_readiness[r]) for r in Readiness},
        scores=scores,
        calibration=calibration_bins(y, p_model, n_bins=n_bins),
        calibration_fought_only=(
            calibration_bins(y[fought], p_model[fought], n_bins=n_bins)
            if fought.sum() >= 20
            else ()
        ),
        segments=segments,
        policies=tuple(rows),
        coefficients=model.coefficients() if cfg.model is ModelKind.LOGREG else None,
        model_fights_vs_adverse=int((fights[Policy.MODEL] & adverse).sum()),
    )
