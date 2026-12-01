"""Tests for the Kaggle benchmark: loader, point-in-time features, leakage-safe BIN risk, runner.

The real dataset is not in the repository, so these tests build files in the same format from
made-up cards (BINs 412345/523456 and invented last-four digits).
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from chargeback_prediction.benchmark import (
    BEHAVIOUR_FEATURES,
    BenchmarkConfig,
    DatasetFormatError,
    build_behaviour_features,
    fit_bin_risk,
    load_transactions,
    parse_transactions,
    render_report,
    run_benchmark,
    write_artifacts,
)
from chargeback_prediction.benchmark.features import NO_HISTORY_HOURS
from chargeback_prediction.benchmark.kaggle import card_key
from chargeback_prediction.benchmark.run import design_matrix
from chargeback_prediction.cli import main

HEADER = ",Card Number,Date,Amount,CBK"
START = datetime(2015, 5, 1)


def _csv(rows: list[tuple[str, datetime, float, bool]]) -> list[str]:
    lines = [HEADER]
    for i, (card, at, amount, cbk) in enumerate(rows):
        lines.append(f"{i},{card},{at:%Y-%m-%d %H:%M:%S},{amount},{'Yes' if cbk else 'No'}")
    return lines


def _feature(matrix_x: np.ndarray, row: int, name: str) -> float:
    return float(matrix_x[row, BEHAVIOUR_FEATURES.index(name)])


def synthetic_kaggle_rows(seed: int = 7, days: int = 30) -> list[tuple[str, datetime, float, bool]]:
    """Legitimate one-off purchases plus fraud bursts: a card charged several times in minutes."""
    rng = random.Random(seed)
    rows: list[tuple[str, datetime, float, bool]] = []
    for i in range(1_500):
        at = START + timedelta(seconds=rng.randrange(days * 86_400))
        bin6 = rng.choice(["412345", "523456"])
        rows.append((f"{bin6}******{i:04d}", at, round(rng.uniform(5, 300), 2), False))
    for j in range(60):
        at = START + timedelta(seconds=rng.randrange(days * 86_400 - 3_600))
        card = f"{rng.choice(['412345', '523456'])}******{9000 + j:04d}"
        amount = round(rng.uniform(5, 300), 2)
        for k in range(rng.randint(3, 6)):
            rows.append((card, at + timedelta(minutes=3 * k), amount, True))
    rows.sort(key=lambda r: r[1])
    return rows


@pytest.fixture
def kaggle_csv(tmp_path: Path) -> Path:
    path = tmp_path / "df.csv"
    path.write_text("\n".join(_csv(synthetic_kaggle_rows())) + "\n", encoding="utf-8")
    return path


# --- loader -----------------------------------------------------------------------------


def test_parse_reduces_cards_to_key_and_bin_and_sorts_by_time() -> None:
    rows = _csv(
        [
            ("523456******0002", START + timedelta(minutes=5), 36.54, False),
            ("412345******0003", START, 69.0, True),
        ]
    )
    txns = parse_transactions(rows)
    assert [t.created_at for t in txns] == [START, START + timedelta(minutes=5)]
    first = txns[0]
    assert (first.bin6, first.amount, first.chargeback, first.network) == (
        "412345",
        69.0,
        True,
        "visa",
    )
    assert txns[1].network == "mastercard"
    assert first.card_key == card_key("412345******0003")
    assert "0003" not in first.card_key
    assert len(first.card_key) == 16


def test_card_key_is_stable_and_distinct() -> None:
    assert card_key("400000******0001") == card_key("400000******0001")
    assert card_key("400000******0001") != card_key("400000******0002")


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([], "unexpected header"),
        (["id,card,date,amount,label"], "unexpected header"),
        ([HEADER], "no transactions"),
        ([HEADER, "0,400000******0001,2015-05-01 00:00:00,10.0"], "expected 5 fields"),
        ([HEADER, "0,400000******0001,yesterday,10.0,No"], "invalid date"),
        ([HEADER, "0,400000******0001,2015-05-01 00:00:00,ten,No"], "invalid amount"),
        ([HEADER, "0,400000******0001,2015-05-01 00:00:00,-1,No"], "non-negative"),
        ([HEADER, "0,400000******0001,2015-05-01 00:00:00,nan,No"], "non-negative"),
        ([HEADER, "0,400000******0001,2015-05-01 00:00:00,10.0,Maybe"], "CBK must be Yes or No"),
        ([HEADER, "0,******0001,2015-05-01 00:00:00,10.0,No"], "BIN"),
        ([HEADER, "x,400000******0001,2015-05-01 00:00:00,10.0,No"], "invalid row id"),
    ],
)
def test_parse_rejects_malformed_files(lines: list[str], message: str) -> None:
    with pytest.raises(DatasetFormatError, match=message):
        parse_transactions(lines)


def test_error_names_the_line() -> None:
    lines = [HEADER, "0,400000******0001,2015-05-01 00:00:00,10.0,No", "1,4000,x,1,No"]
    with pytest.raises(DatasetFormatError, match="line 3"):
        parse_transactions(lines)


# --- features ---------------------------------------------------------------------------


def test_behaviour_features_by_hand() -> None:
    a, b = "400000******0001", "510000******0002"
    t0 = datetime(2015, 5, 2, 3, 0)  # a Saturday night
    txns = parse_transactions(
        _csv(
            [
                (a, t0, 10.0, False),
                (a, t0 + timedelta(minutes=10), 10.0, True),
                (b, t0 + timedelta(minutes=10), 20.0, False),
                (a, t0 + timedelta(hours=2), 25.0, True),
            ]
        )
    )
    m = build_behaviour_features(txns)
    assert m.X.shape == (4, len(BEHAVIOUR_FEATURES))
    first, second, third = 0, 1, 3
    assert _feature(m.X, first, "card_prior_txns_all") == 0
    assert _feature(m.X, first, "hours_since_prev_card_txn") == NO_HISTORY_HOURS
    assert _feature(m.X, first, "is_night") == 1
    assert _feature(m.X, first, "is_weekend") == 1
    assert _feature(m.X, second, "card_prior_txns_1h") == 1
    assert _feature(m.X, second, "same_amount_as_prev") == 1
    assert _feature(m.X, second, "hours_since_prev_card_txn") == pytest.approx(10 / 60)
    assert _feature(m.X, third, "card_prior_txns_1h") == 0
    assert _feature(m.X, third, "card_prior_txns_24h") == 2
    assert _feature(m.X, third, "card_prior_amount_24h") == 20.0
    assert _feature(m.X, third, "card_distinct_amounts_24h") == 1
    assert _feature(m.X, third, "same_amount_as_prev") == 0
    # Card b shares a timestamp with a's second charge: not "earlier", so b's row sees one
    # earlier BIN-400000 charge only through its own BIN (510000), i.e. none.
    b_row = next(i for i, t in enumerate(txns) if t.card_key == card_key(b))
    assert _feature(m.X, b_row, "bin_prior_txns_24h") == 0
    assert _feature(m.X, b_row, "network_mastercard") == 1
    assert m.y.tolist() == [False, True, False, True]


def test_simultaneous_transactions_do_not_see_each_other() -> None:
    card = "400000******0001"
    txns = parse_transactions(_csv([(card, START, 1.0, False), (card, START, 2.0, False)]))
    m = build_behaviour_features(txns)
    assert m.X[:, BEHAVIOUR_FEATURES.index("card_prior_txns_all")].tolist() == [0, 0]


def test_features_are_point_in_time() -> None:
    """Appending later transactions must not change any earlier row's features."""
    rows = synthetic_kaggle_rows(days=10)
    cut = len(rows) // 2
    early = build_behaviour_features(parse_transactions(_csv(rows[:cut])))
    full = build_behaviour_features(parse_transactions(_csv(rows)))
    # Rows sharing the cut timestamp could reorder; compare strictly earlier ones.
    boundary = rows[cut][1]
    keep = np.asarray([t < boundary for t in early.created_at])
    np.testing.assert_array_equal(early.X[keep], full.X[: int(keep.sum())])


def test_unsorted_input_is_rejected() -> None:
    txns = parse_transactions(_csv(synthetic_kaggle_rows(days=2)[:5]))
    with pytest.raises(ValueError, match="sorted"):
        build_behaviour_features(list(reversed(txns)))


# --- BIN risk ---------------------------------------------------------------------------


def test_fit_bin_risk_shrinks_towards_the_prior() -> None:
    bins = ["A"] * 4 + ["B"] * 16
    y = [True, True, False, False] + [False] * 16
    risk = fit_bin_risk(bins, y, strength=10.0)
    assert risk.prior == pytest.approx(0.1)
    assert risk.rates["A"] == pytest.approx((2 + 10 * 0.1) / (4 + 10))
    assert risk.rates["B"] == pytest.approx((0 + 10 * 0.1) / (16 + 10))
    assert risk.transform(["A", "unseen"]).tolist() == pytest.approx([risk.rates["A"], 0.1])


@pytest.mark.parametrize(
    ("bins", "y", "strength"), [([], [], 1.0), (["A"], [True, False], 1.0), (["A"], [True], 0.0)]
)
def test_fit_bin_risk_validates(bins: list[str], y: list[bool], strength: float) -> None:
    with pytest.raises(ValueError, match=r"label|strength"):
        fit_bin_risk(bins, y, strength=strength)


def test_training_rows_never_see_their_own_label() -> None:
    """A BIN seen once in training gets the other folds' prior, not its own chargeback."""
    rows = synthetic_kaggle_rows(days=30)
    rows.append(("777777******0001", START + timedelta(days=1), 10.0, True))
    rows.sort(key=lambda r: r[1])
    behaviour = build_behaviour_features(parse_transactions(_csv(rows)))
    train = np.asarray(
        [t < START + timedelta(days=20) for t in behaviour.created_at], dtype=np.bool_
    )
    X = design_matrix(behaviour, train, BenchmarkConfig())
    row = behaviour.bins.index("777777")
    other_folds_prior = X[row, -1]
    assert other_folds_prior < 0.5  # an in-sample encoding would give (1 + 20p) / 21 > 0.5
    assert other_folds_prior == pytest.approx(behaviour.y[train].mean(), abs=0.02)


# --- runner, report and CLI ---------------------------------------------------------------


def test_benchmark_on_fixture(kaggle_csv: Path) -> None:
    report = run_benchmark(load_transactions(kaggle_csv), BenchmarkConfig(n_resamples=50))
    assert report.split_at == datetime(2015, 5, 24)
    assert report.train_rows + report.test_rows == report.summary.transactions
    assert report.models[0].name.startswith("Amount only")
    # Fraud bursts are only visible through card history, which the amount-only model lacks.
    assert report.best.evaluation.pr_auc > report.amount_only.evaluation.pr_auc + 0.3
    assert report.pr_auc_gain.low > 0
    importances = [value for _, value in report.best.importance]
    assert len(importances) == len(report.best.feature_names)
    assert importances == sorted(importances, reverse=True)
    assert report.summary.chargebacks_on_repeat_cards == report.summary.chargebacks
    assert 0 < report.test_chargebacks_without_history < report.test_chargebacks
    for m in report.models:
        assert m.expected_cost.total_cost <= report.approve_all.total_cost + 1e-9


def test_label_gap_leaves_days_out_of_training(kaggle_csv: Path) -> None:
    txns = load_transactions(kaggle_csv)
    plain = run_benchmark(txns, BenchmarkConfig(n_resamples=5))
    gapped = run_benchmark(txns, BenchmarkConfig(n_resamples=5, label_gap_days=7))
    assert gapped.train_end == plain.split_at - timedelta(days=7)
    assert gapped.test_rows == plain.test_rows
    assert gapped.train_rows < plain.train_rows
    gap_rows = sum(gapped.train_end <= t.created_at < gapped.split_at for t in txns)
    assert gapped.train_rows + gap_rows + gapped.test_rows == len(txns)


def test_report_has_aggregates_only(kaggle_csv: Path, tmp_path: Path) -> None:
    report = run_benchmark(load_transactions(kaggle_csv), BenchmarkConfig(n_resamples=20))
    paths = write_artifacts(report, tmp_path / "out")
    text = paths["report"].read_text(encoding="utf-8") + paths["json"].read_text(encoding="utf-8")
    assert "******" not in text
    for bin6 in ("412345", "523456"):
        assert bin6 not in text
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["summary"]["transactions"] == report.summary.transactions
    assert {m["kind"] for m in data["models"]} == {"logreg", "gbm"}
    assert "PR-AUC" in render_report(report)


def test_benchmark_needs_chargebacks_in_both_windows(tmp_path: Path) -> None:
    rows = [
        (f"400000******{i:04d}", START + timedelta(days=i % 30), 10.0, i < 5) for i in range(90)
    ]
    txns = parse_transactions(_csv(sorted(rows, key=lambda r: r[1])))
    with pytest.raises(ValueError, match="test window needs both"):
        run_benchmark(txns, BenchmarkConfig(n_resamples=5))


@pytest.mark.parametrize(
    "kwargs",
    [{"test_days": 0}, {"label_gap_days": -1}, {"bin_risk_folds": 1}, {"n_resamples": 0}],
)
def test_config_validation(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="must be"):
        BenchmarkConfig(**kwargs)  # type: ignore[arg-type]


def test_cli_benchmark(
    kaggle_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "artifacts"
    code = main(
        [
            "benchmark",
            "--data",
            str(kaggle_csv),
            "--out",
            str(out),
            "--resamples",
            "20",
            "--label-gap-days",
            "3",
        ]
    )
    assert code == 0
    assert (out / "report.md").exists()
    assert (out / "benchmark.json").exists()
    printed = capsys.readouterr().out
    assert "Gradient boosting" in printed
    assert "vs. amount only" in printed


def test_cli_benchmark_reports_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as missing:
        main(["benchmark", "--data", str(tmp_path / "nope.csv")])
    assert missing.value.code == 2
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b,c\n", encoding="utf-8")
    with pytest.raises(SystemExit) as malformed:
        main(["benchmark", "--data", str(bad)])
    assert malformed.value.code == 2
