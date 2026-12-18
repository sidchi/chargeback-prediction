"""Segment robustness: labels, the exact test, per-segment evaluation and monitoring, CLI."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.evaluation.costs import CostModel
from chargeback_prediction.modeling import FeatureMatrix, ModelKind
from chargeback_prediction.monitoring import Status
from chargeback_prediction.segments import (
    Dimension,
    SegmentConfig,
    SegmentLabels,
    SegmentReport,
    calibration_p_value,
    evaluate_segments,
    holm_adjust,
    poisson_binomial_pmf,
    tenure_bucket,
)
from chargeback_prediction.segments import monitor as segment_monitor
from chargeback_prediction.segments.monitor import SegmentMonitorConfig, monitor_segments
from chargeback_prediction.segments.report import (
    render_markdown,
    render_model_card_section,
    to_json,
)
from chargeback_prediction.synthetic import GeneratorConfig, generate

# ------------------------------------------------------------------- Poisson-binomial and Holm


def test_pmf_matches_brute_force_enumeration() -> None:
    p = [0.1, 0.35, 0.6, 0.05, 0.8]
    expected = np.zeros(len(p) + 1)
    for outcome in itertools.product([0, 1], repeat=len(p)):
        expected[sum(outcome)] += math.prod(
            q if o else 1 - q for q, o in zip(p, outcome, strict=True)
        )
    np.testing.assert_allclose(poisson_binomial_pmf(p, len(p)), expected)


def test_truncation_leaves_the_returned_entries_unchanged() -> None:
    p = np.random.default_rng(0).uniform(0, 0.2, 300)
    np.testing.assert_allclose(poisson_binomial_pmf(p, 10), poisson_binomial_pmf(p, 300)[:11])


@pytest.mark.parametrize("bad", [[-0.1], [1.1], [float("nan")], [[0.5]]])
def test_pmf_rejects_invalid_probabilities(bad: Any) -> None:
    with pytest.raises(ValueError, match=r"probabilities|1-D"):
        poisson_binomial_pmf(bad, 1)


def test_pmf_rejects_negative_support() -> None:
    with pytest.raises(ValueError, match="max_k"):
        poisson_binomial_pmf([0.5], -1)


def test_p_value_matches_the_binomial_when_probabilities_are_equal() -> None:
    n, q, observed = 40, 0.1, 10
    pmf = [math.comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(n + 1)]
    expected = 2 * min(sum(pmf[: observed + 1]), sum(pmf[observed:]))
    assert calibration_p_value(observed, np.full(n, q)) == pytest.approx(expected)


def test_p_value_is_accurate_far_into_the_upper_tail() -> None:
    n, q, observed = 500, 0.002, 25
    upper = sum(math.comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(observed, n + 1))
    assert upper < 1e-20  # far below what 1 - cdf could resolve
    assert calibration_p_value(observed, np.full(n, q)) == pytest.approx(2 * upper, rel=1e-6)


def test_p_value_is_capped_at_one() -> None:
    assert calibration_p_value(1, np.full(3, 1 / 3)) == 1.0


def test_p_value_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="observed"):
        calibration_p_value(4, np.full(3, 0.5))


def test_holm_matches_the_textbook_example() -> None:
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_handles_no_tests() -> None:
    assert holm_adjust([0.6, 0.9]) == [1.0, 1.0]
    assert holm_adjust([]) == []


def test_holm_rejects_values_outside_the_unit_interval() -> None:
    with pytest.raises(ValueError, match="p-values"):
        holm_adjust([1.5])


# -------------------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("age", "bucket"),
    [
        (0, "< 30 days"),
        (29.99, "< 30 days"),
        (30, "30-179 days"),
        (180, "180-364 days"),
        (365, "365+ days"),
        (2_000, "365+ days"),
    ],
)
def test_tenure_bucket_edges(age: float, bucket: str) -> None:
    assert tenure_bucket(age) == bucket


def test_tenure_bucket_rejects_negative_ages() -> None:
    with pytest.raises(ValueError, match="account age"):
        tenure_bucket(-1)


def test_labels_join_every_charge_to_its_customer_and_subscription() -> None:
    dataset = generate(GeneratorConfig(n_customers=300, seed=3))
    labels = SegmentLabels.from_dataset(dataset)
    ids = [t.transaction_id for t in dataset.transactions]
    assert list(labels.column(Dimension.NETWORK, ids)) == [
        t.network.value for t in dataset.transactions
    ]
    assert list(labels.column(Dimension.BIN_COUNTRY, ids)) == [
        t.bin_country for t in dataset.transactions
    ]
    plans = {s.subscription_id: s.plan.value for s in dataset.subscriptions}
    assert list(labels.column(Dimension.PLAN, ids)) == [
        plans[t.subscription_id] if t.subscription_id else "one_off" for t in dataset.transactions
    ]


def test_unknown_charges_are_an_error_not_a_dropped_row() -> None:
    labels = SegmentLabels({"a": ("visa", "US", "monthly", "365+ days")})
    with pytest.raises(ValueError, match=r"1 of 2 charges have no segment labels \(first: b\)"):
        labels.column(Dimension.PLAN, ["a", "b"])


# ---------------------------------------------------------------------- per-segment evaluation

Window = tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], tuple[str, ...], SegmentLabels]


def _opposite_miscalibration() -> Window:
    """Calibrated in aggregate; annual disputes at twice the score, monthly at half."""
    n = 2_000
    scores = np.concatenate([np.full(n, 0.05), np.full(n, 0.10)])
    y = np.zeros(2 * n, dtype=np.bool_)
    y[:200] = True  # annual: 200 observed, 100 expected
    y[n : n + 100] = True  # monthly: 100 observed, 200 expected
    ids = tuple(f"t{i}" for i in range(2 * n))
    labels = SegmentLabels(
        {
            t: (
                "visa" if i % 2 else "mastercard",
                "US",
                "annual" if i < n else "monthly",
                "365+ days",
            )
            for i, t in enumerate(ids)
        }
    )
    return y, scores, ids, labels


def _evaluate(window: Window, **overrides: Any) -> SegmentReport:
    y, scores, ids, labels = window
    return evaluate_segments(
        y,
        scores,
        np.full(y.size, 20.0),
        ids,
        labels,
        kind=ModelKind.LOGREG,
        costs=CostModel(),
        config=SegmentConfig(n_resamples=50, **overrides),
    )


def test_finds_miscalibration_that_cancels_in_aggregate() -> None:
    window = _opposite_miscalibration()
    assert window[0].sum() == pytest.approx(window[1].sum())
    report = _evaluate(window)
    assert {s.value for s in report.miscalibrated()} == {"annual", "monthly"}
    by_value = {s.value: s for s in report.of(Dimension.PLAN)}
    assert by_value["annual"].observed_to_expected == pytest.approx(2.0)
    assert by_value["monthly"].observed_to_expected == pytest.approx(0.5)


def test_every_dimension_partitions_the_window() -> None:
    report = _evaluate(_opposite_miscalibration())
    for dim in Dimension:
        assert sum(s.rows for s in report.of(dim)) == report.rows
        assert sum(s.disputes for s in report.of(dim)) == report.disputes


def test_adjusted_p_values_are_never_smaller_than_raw() -> None:
    report = _evaluate(_opposite_miscalibration())
    assert all(s.adjusted_p >= s.p_value for s in report.segments)


def test_ranking_metrics_are_withheld_below_minimum_disputes() -> None:
    report = _evaluate(_opposite_miscalibration(), min_disputes=150)
    by_value = {s.value: s for s in report.of(Dimension.PLAN)}
    assert by_value["monthly"].pr_auc is None
    assert by_value["monthly"].lift is None
    assert by_value["annual"].pr_auc is not None


def test_savings_are_withheld_below_minimum_rows() -> None:
    report = _evaluate(_opposite_miscalibration(), min_rows=10_000)
    assert all(s.savings_per_1k is None for s in report.segments)
    assert report.lowest_saving() is None


def test_lift_is_pr_auc_over_the_segment_base_rate() -> None:
    for s in _evaluate(_opposite_miscalibration()).segments:
        if s.pr_auc is not None:
            assert s.lift is not None
            assert s.lift.estimate == pytest.approx(s.pr_auc.estimate / s.base_rate)


@pytest.mark.parametrize(
    "kwargs", [{"min_disputes": 0}, {"min_rows": 0}, {"alpha": 0.0}, {"alpha": 1.0}]
)
def test_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"support|alpha"):
        SegmentConfig(**kwargs)


def test_rejects_misaligned_or_empty_inputs() -> None:
    y, scores, ids, labels = _opposite_miscalibration()
    with pytest.raises(ValueError, match="one entry per charge"):
        _evaluate((y, scores[:-1], ids, labels))
    with pytest.raises(ValueError, match="at least one charge"):
        _evaluate((y[:0], scores[:0], (), labels))


# -------------------------------------------------------------------------------- rendering


def test_model_card_section_names_the_miscalibrated_segments() -> None:
    text = render_model_card_section(_evaluate(_opposite_miscalibration()))
    assert text.startswith("## Worst segments")
    assert "plan `annual` (200 disputes against 100.0 expected" in text
    assert "plan `monthly` (100 disputes against 200.0 expected" in text


def test_findings_when_nothing_is_miscalibrated_or_large_enough() -> None:
    y, scores, ids, labels = _opposite_miscalibration()
    calibrated = np.zeros_like(y)
    calibrated[:100] = True
    calibrated[2_000:2_200] = True
    text = render_markdown(
        _evaluate((calibrated, scores, ids, labels), min_disputes=10_000, min_rows=10_000)
    )
    assert "no segment rejects calibration" in text
    assert "no segment has the 10000 disputes" in text
    assert "no segment has the 10,000 charges" in text


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (-9.0, -1.0, "loses money here"),
        (1.0, 9.0, "still pays for itself"),
        (-1.0, 9.0, "cannot tell whether"),
    ],
)
def test_saving_verdict_follows_the_interval(
    monkeypatch: pytest.MonkeyPatch, low: float, high: float, verdict: str
) -> None:
    from chargeback_prediction.evaluation.bootstrap import Interval
    from chargeback_prediction.evaluation.bootstrap import bootstrap as real
    from chargeback_prediction.modeling import average_precision

    def fake(statistic: Any, *args: Any, **kwargs: Any) -> Interval:
        if statistic is average_precision:
            return real(statistic, *args, **kwargs)
        return Interval((low + high) / 2, low, high, 0.95)

    monkeypatch.setattr("chargeback_prediction.segments.evaluate.bootstrap", fake)
    assert verdict in render_markdown(_evaluate(_opposite_miscalibration()))


def test_json_round_trips_and_keeps_withheld_metrics_null() -> None:
    payload = json.loads(json.dumps(to_json(_evaluate(_opposite_miscalibration(), min_rows=9_999))))
    assert payload["rows"] == 4_000
    assert all(s["savings_per_1k"] is None for s in payload["segments"])


# ------------------------------------------------------------------------------- monitoring


@dataclass
class _ScoreIsFirstFeature:
    """Stub classifier whose predicted probability is the first feature."""

    def predict_proba(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.column_stack([1 - X[:, 0], X[:, 0]])


T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _matrix(window: Window) -> FeatureMatrix:
    y, scores, ids, _ = window
    return FeatureMatrix(
        X=scores.reshape(-1, 1),
        y=y,
        mature=np.ones(y.size, dtype=np.bool_),
        created_at=tuple(T0 + timedelta(minutes=i) for i in range(y.size)),
        transaction_ids=ids,
        feature_names=("score",),
    )


def _monitor(monitored_from: datetime = T0) -> segment_monitor.SegmentMonitorReport:
    window = _opposite_miscalibration()
    model: Any = _ScoreIsFirstFeature()
    return monitor_segments(model, _matrix(window), window[3], monitored_from)


def test_monitor_alerts_on_segments_that_cancel_in_aggregate() -> None:
    report = _monitor()
    assert report.status is Status.ALERT
    flagged = {c.value for c in report.checks if c.status is Status.ALERT}
    assert {"annual", "monthly"} <= flagged


def test_monitor_is_pending_until_enough_labels_mature() -> None:
    report = _monitor(T0 + timedelta(minutes=3_900))
    assert report.status is Status.PENDING
    assert report.matured_rows == 100
    assert "pending" in segment_monitor.summary_lines(report)[0]
    assert "Pending: 100 matured charges" in segment_monitor.render_markdown(report)
    assert segment_monitor.to_json(report)["checks"] == []


@pytest.mark.parametrize(
    ("p", "status"), [(0.001, Status.ALERT), (0.02, Status.WARN), (0.2, Status.OK)]
)
def test_monitor_status_levels(p: float, status: Status) -> None:
    assert SegmentMonitorConfig().status(p) is status


@pytest.mark.parametrize(
    "kwargs", [{"alert_alpha": 0.1}, {"warn_alpha": 1.0}, {"min_labeled_rows": 0}]
)
def test_monitor_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"alpha|min_labeled_rows"):
        SegmentMonitorConfig(**kwargs)


# -------------------------------------------------------------------------------------- CLI


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("segments")
    data, features = str(root / "data"), str(root / "features.csv")
    assert main(["generate", "--out", data, "--customers", "1500", "--seed", "11"]) == 0
    assert main(["features", "--data", data, "--out", features]) == 0
    assert main(["train", "--features", features, "--out", str(root / "models")]) == 0
    return root


def test_evaluate_with_data_writes_segments_and_extends_the_model_card(workspace: Path) -> None:
    out = workspace / "evaluation"
    args = [
        "evaluate",
        "--features",
        str(workspace / "features.csv"),
        "--out",
        str(out),
        "--model",
        "logreg",
        "--resamples",
        "40",
    ]
    assert main(args) == 0
    plain = (out / "model_card.md").read_text(encoding="utf-8")
    assert not (out / "segments.md").exists()

    assert main([*args, "--data", str(workspace / "data")]) == 0
    card = (out / "model_card.md").read_text(encoding="utf-8")
    assert card.startswith(plain)
    assert card.count("## Worst segments") == 1
    assert "## Account tenure" in (out / "segments.md").read_text(encoding="utf-8")
    assert json.loads((out / "segments.json").read_text(encoding="utf-8"))["model"] == "logreg"


def test_evaluate_reports_a_missing_dataset(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "evaluate",
                "--features",
                str(workspace / "features.csv"),
                "--data",
                str(workspace / "nope"),
            ]
        )
    assert "run `cbp generate` first" in capsys.readouterr().err


def test_monitor_with_data_adds_the_segment_section(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = workspace / "monitoring"
    args = [
        "monitor",
        "--features",
        str(workspace / "features.csv"),
        "--models",
        str(workspace / "models"),
        "--out",
        str(out),
        "--data",
        str(workspace / "data"),
    ]
    assert main(args) == 0
    assert "segments:" in capsys.readouterr().out
    assert "## Calibration by segment" in (out / "report.md").read_text(encoding="utf-8")
    assert "segments" in json.loads((out / "monitoring.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("segment_status", "exit_code"), [(Status.ALERT, 1), (Status.OK, 0)])
def test_segment_status_counts_towards_fail_on(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, segment_status: Status, exit_code: int
) -> None:
    from chargeback_prediction import monitoring

    real = monitoring.monitor

    def quiet(*args: Any, **kwargs: Any) -> Any:
        # One window that is fine in aggregate, so only the segment status can fail the run.
        report = real(*args, **kwargs)
        window = replace(report.windows[0], drift_status=Status.OK, calibration=None, reasons=())
        return replace(report, windows=(window,))

    check = segment_monitor.SegmentCheck(
        Dimension.PLAN, "annual", 600, 60, 30.0, 0.0001, segment_status
    )
    stub = segment_monitor.SegmentMonitorReport(SegmentMonitorConfig(), 600, (check,))
    monkeypatch.setattr(monitoring, "monitor", quiet)
    monkeypatch.setattr(segment_monitor, "monitor_segments", lambda *a, **k: stub)
    code = main(
        [
            "monitor",
            "--features",
            str(workspace / "features.csv"),
            "--models",
            str(workspace / "models"),
            "--out",
            str(workspace / "monitoring-fail-on"),
            "--data",
            str(workspace / "data"),
            "--fail-on",
            "alert",
        ]
    )
    assert code == exit_code
