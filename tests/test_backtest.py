from __future__ import annotations

import csv
import dataclasses
import itertools
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from chargeback_prediction.backtest import (
    BacktestConfig,
    BacktestReport,
    cadence_label,
    walk_forward,
)
from chargeback_prediction.backtest.report import render_markdown, to_json, write_artifacts
from chargeback_prediction.backtest.walk_forward import _serving_origin
from chargeback_prediction.cli import main
from chargeback_prediction.evaluation import CostModel, PolicyKind, policy_outcome, row_costs
from chargeback_prediction.features import FEATURE_NAMES
from chargeback_prediction.modeling import FeatureMatrix
from chargeback_prediction.monitoring import Status
from chargeback_prediction.synthetic.config import MAX_DISPUTE_WINDOW_DAYS

START = datetime(2024, 1, 1, tzinfo=UTC)
AMOUNTS = np.array([9.99, 14.99, 49.99, 119.99])
SIGNAL = next(i for i, name in enumerate(FEATURE_NAMES) if name != "amount_usd")
"""The one informative column of :func:`synthetic_matrix`."""


def synthetic_matrix(
    *, days: int = 900, per_day: int = 40, shift_day: int | None = None, seed: int = 0
) -> FeatureMatrix:
    """A controlled history: one informative feature, the rest noise.

    With ``shift_day`` the dispute log-odds jump by 1.2 for every charge from that day on, a
    regime change a stale model cannot know about.
    """
    rng = np.random.default_rng(seed)
    n = days * per_day
    t = np.sort(rng.uniform(0, days, n))
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    X[:, FEATURE_NAMES.index("amount_usd")] = rng.choice(AMOUNTS, size=n)
    logit = -4.0 + 1.5 * X[:, SIGNAL]
    if shift_day is not None:
        logit += np.where(t >= shift_day, 1.2, 0.0)
    y = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))
    created = tuple(START + timedelta(days=float(d)) for d in t)
    snapshot = START + timedelta(days=days)
    mature = np.array([c + timedelta(days=MAX_DISPUTE_WINDOW_DAYS) <= snapshot for c in created])
    return FeatureMatrix(
        X=X,
        y=y,
        mature=mature,
        created_at=created,
        transaction_ids=tuple(f"txn_{i:06d}" for i in range(n)),
    )


FAST = {"min_train_days": 90, "train_window_days": 90, "n_resamples": 200}


@pytest.fixture(scope="module")
def stationary() -> BacktestReport:
    return walk_forward(synthetic_matrix(), BacktestConfig(**FAST))  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def shifted() -> BacktestReport:
    return walk_forward(synthetic_matrix(shift_day=300), BacktestConfig(**FAST))  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ config


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cadences": ()}, "at least one cadence"),
        ({"cadences": (30, 30)}, "distinct"),
        ({"cadences": (45,)}, "multiple of step_days"),
        ({"cadences": (0,)}, "multiple of step_days"),
        ({"step_days": 0}, "step_days"),
        ({"label_gap_days": -1}, "label_gap_days"),
        ({"min_train_days": 0}, "min_train_days"),
        ({"min_train_days": 180, "train_window_days": 90}, "train_window_days"),
        ({"retrain_cost_usd": -1.0}, "retrain_cost_usd"),
        ({"min_window_rows": 0}, "min_window_rows"),
        ({"z_warn": 3.0, "z_alert": 2.0}, "z_warn"),
        ({"level": 1.0}, "level"),
    ],
)
def test_config_rejects_bad_values(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BacktestConfig(**kwargs)  # type: ignore[arg-type]


def test_cadences_are_ordered_most_frequent_first_with_never_last() -> None:
    cfg = BacktestConfig(cadences=(None, 180, 30, 90))
    assert cfg.ordered_cadences() == (30, 90, 180, None)


def test_cadence_labels() -> None:
    assert cadence_label(30) == "monthly (30 d)"
    assert cadence_label(90) == "quarterly (90 d)"
    assert cadence_label(60) == "every 60 d"
    assert cadence_label(None) == "never (frozen)"


@pytest.mark.parametrize(
    ("cadence", "expected"),
    [
        (30, [0, 1, 2, 3, 4, 5, 6]),
        (90, [0, 0, 0, 3, 3, 3, 6]),
        (180, [0, 0, 0, 0, 0, 0, 6]),
        (None, [0] * 7),
    ],
)
def test_serving_origin_follows_the_cadence(cadence: int | None, expected: list[int]) -> None:
    assert [_serving_origin(i, cadence, 30) for i in range(7)] == expected


# ---------------------------------------------------------------------- costs helper


def test_row_costs_sum_to_the_policy_total() -> None:
    rng = np.random.default_rng(3)
    y = rng.random(500) < 0.1
    amounts = rng.choice(AMOUNTS, size=500)
    blocked = rng.random(500) < 0.2
    costs = CostModel()
    per_row = row_costs(y, amounts, blocked, costs)
    outcome = policy_outcome(PolicyKind.EXPECTED_COST, y, amounts, blocked, costs)
    assert per_row.shape == (500,)
    assert per_row.sum() == pytest.approx(outcome.total_cost)
    # A blocked dispute costs only the action; an approved legitimate charge costs nothing.
    assert per_row[y & blocked] == pytest.approx(costs.action_cost_usd)
    assert (per_row[~y & ~blocked] == 0).all()


# --------------------------------------------------------------------- walk-forward


def test_training_data_ends_one_label_gap_before_each_origin(stationary: BacktestReport) -> None:
    gap = timedelta(days=stationary.config.label_gap_days)
    for result in stationary.results:
        for w in result.windows:
            assert w.train_end == w.trained_at - gap
            assert w.trained_at <= w.window.start
            assert w.data_age_days >= stationary.config.label_gap_days


def test_training_rows_are_exactly_the_matured_rows_in_the_training_window() -> None:
    matrix = synthetic_matrix(days=600)
    report = walk_forward(matrix, BacktestConfig(**FAST, cadences=(30,)))  # type: ignore[arg-type]
    mature = matrix.subset(matrix.mature)
    for w in report.results[0].windows:
        lo = w.train_end - timedelta(days=90)
        expected = sum(lo <= t < w.train_end for t in mature.created_at)
        assert w.train_rows == expected


def test_first_origin_leaves_room_for_history_and_the_label_gap(
    stationary: BacktestReport,
) -> None:
    cfg = stationary.config
    assert stationary.data_start == START
    assert stationary.first_origin == START + timedelta(
        days=cfg.min_train_days + cfg.label_gap_days
    )
    starts = [w.start for w in stationary.windows]
    assert all(b - a == timedelta(days=cfg.step_days) for a, b in itertools.pairwise(starts))
    # Only windows whose charges have final labels are scored.
    assert all(w.label_coverage > 0 for w in stationary.windows)
    assert len(stationary.windows) >= 15


def test_cadences_share_models_and_age_as_scheduled(stationary: BacktestReport) -> None:
    monthly, quarterly, half, never = stationary.results
    n = len(stationary.windows)
    assert [r.cadence for r in stationary.results] == [30, 90, 180, None]
    assert monthly.retrains == n
    assert quarterly.retrains == -(-n // 3)
    assert never.retrains == 1
    assert all(w.days_since_retrain == 0 for w in monthly.windows)
    assert [w.days_since_retrain for w in quarterly.windows[:6]] == [0, 30, 60, 0, 30, 60]
    assert [w.days_since_retrain for w in never.windows] == [30 * i for i in range(n)]
    # A model is fitted and scored once per (origin, window): cadences reuse the same object.
    assert quarterly.windows[0] is monthly.windows[0]
    assert quarterly.windows[3] is monthly.windows[3]
    assert half.windows[1] is never.windows[1]


def test_savings_add_up(stationary: BacktestReport) -> None:
    cfg = stationary.config
    for r in stationary.results:
        per_window = sum(w.approve_all.total_cost - w.policy.total_cost for w in r.windows)
        assert r.gross_savings == pytest.approx(per_window)
        assert r.net_savings == pytest.approx(r.gross_savings - r.retrains * cfg.retrain_cost_usd)
        assert r.row_costs.sum() == pytest.approx(sum(w.policy.total_cost for w in r.windows))
        assert r.row_costs.size == r.rows == sum(w.rows for w in stationary.windows)


def test_paired_difference_is_zero_for_the_best_and_negative_estimates_for_the_rest(
    stationary: BacktestReport,
) -> None:
    best = stationary.result(stationary.best)
    assert stationary.comparisons[stationary.best].estimate == 0.0
    for r in stationary.results:
        diff = stationary.comparisons[r.cadence]
        assert diff.low <= diff.estimate <= diff.high
        assert diff.estimate == pytest.approx(
            best_gap := r.net_savings_per_1k - best.net_savings_per_1k
        )
        assert best_gap <= 1e-9


def test_on_a_stationary_history_the_least_frequent_cadence_is_enough(
    stationary: BacktestReport,
) -> None:
    assert stationary.eligible == (30, 90, 180, None)
    assert set(stationary.stale_alerts.values()) == {0}
    # Retraining costs money and buys nothing measurable, so never retraining wins...
    assert stationary.recommended is None
    assert stationary.comparisons[None].high >= 0
    # ...while the frozen model ranks as well as the freshest one.
    monthly, never = stationary.result(30), stationary.result(None)
    assert never.pr_aucs.mean() == pytest.approx(monthly.pr_aucs.mean(), abs=0.03)
    assert "Never retraining is the recommended cadence" in stationary.headline()


def test_after_a_regime_change_a_frozen_model_is_ruled_out(shifted: BacktestReport) -> None:
    monthly, never = shifted.result(30), shifted.result(None)
    # The frozen model keeps predicting the old dispute rate: observed far above expected.
    assert never.worst_z > shifted.config.z_alert
    assert shifted.stale_alerts[None] >= 3
    assert shifted.stale_alerts[30] == 0
    assert None not in shifted.eligible
    assert shifted.recommended is not None
    # Once its training window has moved past the change, the monthly model is calibrated.
    late = [w for w in monthly.windows if w.train_end - timedelta(days=90) > START + timedelta(300)]
    assert late
    assert all(w.calibration.status is not Status.ALERT for w in late)
    assert "Never retraining is ruled out" in shifted.headline()


def test_free_retraining_after_a_regime_change_favours_retraining() -> None:
    report = walk_forward(
        synthetic_matrix(shift_day=300),
        BacktestConfig(**FAST, retrain_cost_usd=0.0),  # type: ignore[arg-type]
    )
    never = report.result(None)
    assert report.result(report.best).net_savings > never.net_savings
    assert report.recommended in (30, 90, 180)


def test_break_even_compares_adjacent_cadences(stationary: BacktestReport) -> None:
    by_cadence = {r.cadence: r for r in stationary.results}
    assert [(b.frequent, b.sparse) for b in stationary.break_evens] == [
        (30, 90),
        (90, 180),
        (180, None),
    ]
    for b in stationary.break_evens:
        a, s = by_cadence[b.frequent], by_cadence[b.sparse]
        assert b.extra_retrains == a.retrains - s.retrains
        assert b.per_retrain == pytest.approx(
            (a.gross_savings - s.gross_savings) / b.extra_retrains
        )
        assert b.at_volume(2 * b.monthly_charges) == pytest.approx(2 * b.per_retrain)


def test_a_short_history_is_flagged() -> None:
    report = walk_forward(
        synthetic_matrix(days=450),
        BacktestConfig(**FAST),  # type: ignore[arg-type]
    )
    assert len(report.windows) < 6
    caveats = " ".join(report.caveats())
    assert "too few to see a model age" in caveats
    assert "serve the same models" in caveats


def test_too_short_a_history_raises() -> None:
    with pytest.raises(ValueError, match="history too short"):
        walk_forward(synthetic_matrix(days=300), BacktestConfig(**FAST))  # type: ignore[arg-type]


def test_a_history_without_matured_rows_raises() -> None:
    matrix = synthetic_matrix(days=400)
    fresh = dataclasses.replace(matrix, mature=np.zeros(len(matrix), dtype=np.bool_))
    with pytest.raises(ValueError, match="no matured rows"):
        walk_forward(fresh, BacktestConfig(**FAST))  # type: ignore[arg-type]


def test_backtest_is_deterministic() -> None:
    matrix = synthetic_matrix(days=600)
    a = walk_forward(matrix, BacktestConfig(**FAST))  # type: ignore[arg-type]
    b = walk_forward(matrix, BacktestConfig(**FAST))  # type: ignore[arg-type]
    assert to_json(a) == to_json(b)


# ------------------------------------------------------------------------- reports


def test_markdown_report_lists_every_cadence_and_window(shifted: BacktestReport) -> None:
    md = render_markdown(shifted)
    assert md.startswith("# Walk-forward backtest")
    assert shifted.headline() in md
    for r in shifted.results:
        assert f"| {r.label}" in md
    for w in shifted.windows:
        assert f"| {w.start:%Y-%m-%d} |" in md
    assert "✅" in md
    assert "**+" in md  # alerting z values are bold


def test_json_report_round_trips(shifted: BacktestReport) -> None:
    data = json.loads(json.dumps(to_json(shifted)))
    assert data["recommended_cadence_days"] == shifted.recommended
    assert [c["cadence_days"] for c in data["cadences"]] == [30, 90, 180, None]
    assert len(data["windows"]) == len(shifted.windows)
    assert data["cadences"][-1]["staleness_alerts"] == shifted.stale_alerts[None]


def test_write_artifacts(tmp_path: Path, stationary: BacktestReport) -> None:
    paths = write_artifacts(stationary, tmp_path / "bt")
    assert paths["figure"].read_bytes().startswith(b"\x89PNG")
    assert "](backtest.png)" in paths["report"].read_text(encoding="utf-8")
    assert json.loads(paths["metrics"].read_text(encoding="utf-8"))["model"] == "logreg"


# ----------------------------------------------------------------------------- CLI


def _write_csv(matrix: FeatureMatrix, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ("transaction_id", "created_at", *FEATURE_NAMES, "disputed", "label_mature")
        )
        for i in range(len(matrix)):
            writer.writerow(
                (
                    matrix.transaction_ids[i],
                    matrix.created_at[i].isoformat(),
                    *(f"{v:.6g}" for v in matrix.X[i]),
                    "true" if matrix.y[i] else "false",
                    "true" if matrix.mature[i] else "false",
                )
            )
    return path


@pytest.fixture(scope="module")
def features_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("backtest-cli")
    return _write_csv(synthetic_matrix(days=600, shift_day=200), root / "features.csv")


def test_backtest_command(
    features_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bt"
    args = ["backtest", "--features", str(features_csv), "--out", str(out), "--resamples", "50"]
    args += ["--min-train-days", "90", "--cadence", "30", "--cadence", "never"]
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "monthly (30 d)" in printed
    assert "never (frozen)" in printed
    assert "quarterly" not in printed
    assert "recommended cadence" in printed
    data = json.loads((out / "backtest.json").read_text(encoding="utf-8"))
    assert data["config"]["cadences_days"] == [30, None]
    assert (out / "report.md").exists()
    assert (out / "backtest.png").exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--cadence", "monthly"], "invalid cadence"),
        (["--cadence", "45"], "multiple of step_days"),
        (["--min-train-days", "500"], "history too short"),
    ],
)
def test_backtest_command_rejects_bad_input(
    features_csv: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["backtest", "--features", str(features_csv), "--out", str(tmp_path), *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_backtest_command_needs_a_feature_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["backtest", "--features", str(tmp_path / "missing.csv")])
    assert "run `cbp features` first" in capsys.readouterr().err
