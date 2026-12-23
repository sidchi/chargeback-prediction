from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.conformal import (
    Band,
    ConformalConfig,
    ConformalPredictor,
    ConformalReport,
    ReviewDesk,
    conformal_quantile,
    conformal_split,
    review_queue_row_costs,
    run_conformal,
    wilson_interval,
)
from chargeback_prediction.conformal.report import (
    FIGURE,
    render_markdown,
    to_json,
    under_covered_months,
    write_artifacts,
)
from chargeback_prediction.evaluation.costs import CostModel, row_costs
from chargeback_prediction.features import build_feature_frame, build_features
from chargeback_prediction.modeling import FeatureMatrix
from chargeback_prediction.synthetic import GeneratorConfig, generate

COSTS = CostModel()
GAP = 30
"""Short label gap so a two-year synthetic dataset has room for three windows."""


@pytest.fixture(scope="module")
def matrix() -> FeatureMatrix:
    ds = generate(GeneratorConfig(n_customers=4_000, days=730, seed=3))
    return FeatureMatrix.from_frame(build_feature_frame(ds))


@pytest.fixture(scope="module")
def config() -> ConformalConfig:
    return ConformalConfig(label_gap_days=GAP, n_resamples=50)


# ------------------------------------------------------------------ quantile


def test_quantile_takes_the_ceiling_rank() -> None:
    scores = np.arange(1, 100) / 100.0  # n = 99
    # ceil(100 * 0.9) = 90th smallest; naive float math gives 90.00000000000001 -> rank 91.
    assert conformal_quantile(scores, 0.9) == pytest.approx(0.90)
    assert conformal_quantile(scores, 0.5) == pytest.approx(0.50)


def test_quantile_is_inf_when_calibration_is_too_small() -> None:
    # n = 8, coverage 0.9: ceil(9 * 0.9) = 9 > 8, so only "always include" is valid.
    assert math.isinf(conformal_quantile(np.linspace(0, 1, 8), 0.9))
    assert math.isinf(conformal_quantile([], 0.5))
    assert conformal_quantile(np.linspace(0, 1, 9), 0.9) == pytest.approx(1.0)


def test_quantile_is_order_invariant_and_validates() -> None:
    a = np.array([0.3, 0.1, 0.9, 0.5, 0.7])
    assert conformal_quantile(a, 0.5) == conformal_quantile(np.sort(a), 0.5)
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="coverage"):
            conformal_quantile(a, bad)
    with pytest.raises(ValueError, match="NaN"):
        conformal_quantile([0.1, math.nan], 0.5)
    with pytest.raises(ValueError, match="1-D"):
        conformal_quantile(np.zeros((2, 2)), 0.5)


# ------------------------------------------------------------------ predictor


def test_sets_follow_the_calibrated_thresholds() -> None:
    p_cal = np.array([0.01, 0.02, 0.03, 0.04, 0.5, 0.6, 0.7, 0.8])
    y_cal = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
    # 4 per class, coverage 0.8: ceil(5 * 0.8) = 4 -> largest score of each class.
    pred = ConformalPredictor.fit(p_cal, y_cal, alpha_dispute=0.2, alpha_clean=0.2)
    assert pred.q_clean == pytest.approx(0.04)
    assert pred.q_dispute == pytest.approx(0.5)  # 1 - 0.5, the weakest dispute
    assert pred.dispute_cutoff == pytest.approx(0.5)
    assert pred.clean_cutoff == pytest.approx(0.04)
    assert not pred.is_trivial

    sets = pred.sets([0.0, 0.04, 0.3, 0.5, 0.99])
    assert sets.has_clean.tolist() == [True, True, False, False, False]
    assert sets.has_dispute.tolist() == [False, False, False, True, True]
    assert sets.bands.tolist() == [
        Band.APPROVE,
        Band.APPROVE,
        Band.EMPTY,  # in the gap between the two classes: neither label conforms
        Band.BLOCK,
        Band.BLOCK,
    ]
    assert sets.sizes.tolist() == [1, 1, 0, 1, 1]


def test_overlapping_classes_give_review_sets() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 400)
    y = rng.uniform(0, 1, 400) < p
    sets = ConformalPredictor.fit(p, y, alpha_dispute=0.1, alpha_clean=0.1).sets(p)
    assert (sets.bands == Band.REVIEW).any()
    assert sets.sizes.max() == 2


def test_covers_checks_the_true_label_only() -> None:
    p_cal = np.array([0.1, 0.2, 0.8, 0.9])
    y_cal = np.array([0, 0, 1, 1], dtype=bool)
    sets = ConformalPredictor.fit(p_cal, y_cal, alpha_dispute=0.5, alpha_clean=0.5).sets([0.1, 0.9])
    assert sets.covers([False, True]).tolist() == [True, True]
    assert sets.covers([True, False]).tolist() == [False, False]


def test_too_few_rows_make_the_predictor_trivial() -> None:
    y = np.array([False] * 50 + [True] * 3)
    pred = ConformalPredictor.fit(np.linspace(0, 1, 53), y, alpha_dispute=0.1)
    assert pred.is_trivial
    assert pred.dispute_cutoff == 0.0
    # "dispute" is always in the set, so every dispute is covered.
    assert pred.sets(np.linspace(0, 1, 11)).has_dispute.all()


def test_fit_and_sets_validate_inputs() -> None:
    with pytest.raises(ValueError, match="alpha_dispute"):
        ConformalPredictor.fit([0.1, 0.9], [False, True], alpha_dispute=1.0)
    with pytest.raises(ValueError, match="alpha_clean"):
        ConformalPredictor.fit([0.1, 0.9], [False, True], alpha_clean=0.0)
    with pytest.raises(ValueError, match="equal length"):
        ConformalPredictor.fit([0.1, 0.9], [False])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ConformalPredictor.fit([0.1, 1.5], [False, True])
    pred = ConformalPredictor.fit([0.1, 0.9], [False, True])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pred.sets([-0.1])


@pytest.mark.parametrize(("alpha", "n_cal"), [(0.1, 99), (0.2, 149), (0.05, 199)])
def test_class_conditional_coverage_is_valid_and_tight_when_exchangeable(
    alpha: float, n_cal: int
) -> None:
    """Average coverage over many calibration draws is in [1 - alpha, 1 - alpha + 1/(n+1)]."""
    rng = np.random.default_rng(42)
    trials, n_test = 600, 400
    dispute_cov, clean_cov = [], []
    for _ in range(trials):
        # A deliberately miscalibrated score: validity must not depend on calibration.
        p = rng.beta(0.6, 6.0, n_cal + n_test)
        y = rng.uniform(0, 1, p.size) < np.sqrt(p)
        cal, test = slice(0, n_cal), slice(n_cal, None)
        pred = ConformalPredictor.fit(p[cal], y[cal], alpha_dispute=alpha, alpha_clean=alpha)
        covered = pred.sets(p[test]).covers(y[test])
        yt = y[test]
        if yt.any():
            dispute_cov.append(covered[yt].mean())
        if (~yt).any():
            clean_cov.append(covered[~yt].mean())
    slack = 0.01  # Monte Carlo error of the mean over trials
    # The finite-sample slack depends on the *class* count in calibration (< n_cal).
    for cov in (np.mean(dispute_cov), np.mean(clean_cov)):
        assert cov >= 1.0 - alpha - slack
        assert cov <= 1.0 - alpha + 0.05 + slack


# ------------------------------------------------------------------ stats


def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)
    low0, high0 = wilson_interval(0, 10)
    assert low0 == 0.0
    assert 0.2 < high0 < 0.32
    assert wilson_interval(10, 10)[1] == 1.0


def test_wilson_interval_edge_cases() -> None:
    low, high = wilson_interval(0, 0)
    assert math.isnan(low)
    assert math.isnan(high)
    narrow = wilson_interval(900, 1_000)
    wide = wilson_interval(900, 1_000, level=0.99)
    assert wide[0] < narrow[0] < 0.9 < narrow[1] < wide[1]
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(11, 10)
    with pytest.raises(ValueError, match="level"):
        wilson_interval(1, 10, level=1.0)


# ------------------------------------------------------------------ split


def test_split_respects_time_order_and_label_gaps(matrix: FeatureMatrix) -> None:
    sp = conformal_split(matrix, label_gap_days=GAP)
    gap = timedelta(days=GAP)
    assert max(sp.train.created_at) < sp.train_end <= sp.cal_start - gap
    assert min(sp.calibration.created_at) >= sp.cal_start
    assert max(sp.calibration.created_at) < sp.cal_end == sp.cutoff - gap
    assert min(sp.test.created_at) >= sp.cutoff
    assert sp.dropped_in_gaps > 0
    assert sp.dropped_immature == len(matrix) - int(matrix.mature.sum())
    for part in (sp.train, sp.calibration, sp.test):
        assert part.mature.all()
        assert part.y.any()


def test_split_rejects_bad_parameters_and_short_histories(matrix: FeatureMatrix) -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        conformal_split(matrix, test_fraction=0.0)
    with pytest.raises(ValueError, match="< 1"):
        conformal_split(matrix, test_fraction=0.6, calibration_fraction=0.5)
    with pytest.raises(ValueError, match="label_gap_days"):
        conformal_split(matrix, label_gap_days=-1)
    with pytest.raises(ValueError, match="window is empty"):
        conformal_split(matrix)  # two 120-day gaps swallow a two-year dataset's train window


# ------------------------------------------------------------------ costs


def test_unqueued_charges_cost_what_approving_them_costs() -> None:
    y = np.array([True, False, True, False])
    amounts = np.array([20.0, 50.0, 80.0, 10.0])
    got = review_queue_row_costs(np.zeros(4, bool), y, amounts, COSTS)
    assert got == pytest.approx(row_costs(y, amounts, np.zeros(4, bool), COSTS))


def test_a_perfect_desk_blocks_disputes_and_approves_clean_charges() -> None:
    y = np.array([True, False])
    amounts = np.array([40.0, 40.0])
    desk = ReviewDesk(cost_usd=3.0, accuracy=1.0)
    got = review_queue_row_costs(np.ones(2, bool), y, amounts, COSTS, desk)
    assert got.tolist() == pytest.approx([3.0 + COSTS.action_cost_usd, 3.0])


def test_a_useless_desk_pays_for_the_review_and_still_errs() -> None:
    y = np.array([True, False])
    amounts = np.array([40.0, 40.0])
    desk = ReviewDesk(cost_usd=2.0, accuracy=0.0)
    got = review_queue_row_costs(np.ones(2, bool), y, amounts, COSTS, desk)
    assert got[0] == pytest.approx(2.0 + float(COSTS.chargeback_cost(40.0)))
    assert got[1] == pytest.approx(
        2.0 + float(COSTS.false_decline_cost(40.0)) + COSTS.action_cost_usd
    )


def test_cost_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="equal length"):
        review_queue_row_costs(np.ones(2, bool), np.ones(3, bool), np.ones(3), COSTS)
    with pytest.raises(ValueError, match="cost_usd"):
        ReviewDesk(cost_usd=-1.0)
    with pytest.raises(ValueError, match="accuracy"):
        ReviewDesk(accuracy=1.5)


# ------------------------------------------------------------------ end to end


@pytest.fixture(scope="module")
def report(matrix: FeatureMatrix, config: ConformalConfig) -> ConformalReport:
    return run_conformal(matrix, config)


def test_run_reports_coverage_with_intervals(report: ConformalReport) -> None:
    d, c = report.coverage
    assert (d.label, c.label) == ("dispute", "clean")
    assert d.n == int(report.split.test.y.sum())
    assert c.n == len(report.split.test) - d.n
    for row in (d, c):
        assert row.low <= row.rate <= row.high
    # The shuffled control is exchangeable by construction, so it must hold the guarantee.
    assert report.control[1].rate >= 0.9 - 0.02
    assert report.control[0].rate >= 0.9 - 0.12  # few disputes, so a wide tolerance


def test_bands_partition_the_test_window(report: ConformalReport) -> None:
    assert sum(b.n for b in report.bands) == len(report.split.test)
    assert sum(b.disputes for b in report.bands) == int(report.split.test.y.sum())
    assert sum(b.share for b in report.bands) == pytest.approx(1.0)
    assert 0.0 <= report.mean_set_size <= 2.0


def test_frontier_trades_recall_for_queue_size(report: ConformalReport) -> None:
    alphas = [f.alpha for f in report.frontier]
    assert alphas == sorted(alphas)
    queues = [f.queue_share for f in report.frontier]
    cutoffs = [f.cutoff for f in report.frontier]
    assert queues == sorted(queues, reverse=True)  # larger alpha, smaller queue
    assert cutoffs == sorted(cutoffs)
    for f in report.frontier:
        assert f.coverage.target == pytest.approx(1.0 - f.alpha)
        assert math.isfinite(f.vs_expected_cost_per_1k.estimate)


def test_months_cover_the_test_window(report: ConformalReport) -> None:
    assert sum(m.n for m in report.months) == len(report.split.test)
    assert sum(m.disputes for m in report.months) == int(report.split.test.y.sum())
    assert [m.month for m in report.months] == sorted(m.month for m in report.months)
    assert all(isinstance(m, str) for m in under_covered_months(report))


def test_policies_include_the_references(report: ConformalReport) -> None:
    labels = [p.label for p in report.policies]
    assert labels[0].startswith("Approve everything")
    assert labels[1].startswith("Expected-cost rule")
    assert labels[2].startswith("Review queue")
    approve_all = report.policies[0]
    assert approve_all.saving_vs_approve_all.estimate == pytest.approx(0.0)
    assert len(report.sensitivity) == 9


def test_run_is_deterministic(matrix: FeatureMatrix, config: ConformalConfig) -> None:
    a, b = run_conformal(matrix, config), run_conformal(matrix, config)
    assert to_json(a) == to_json(b)


def test_alpha_in_config_moves_the_thresholds(matrix: FeatureMatrix) -> None:
    loose = run_conformal(
        matrix, ConformalConfig(label_gap_days=GAP, alpha_dispute=0.4, n_resamples=10)
    )
    tight = run_conformal(
        matrix, ConformalConfig(label_gap_days=GAP, alpha_dispute=0.05, n_resamples=10)
    )
    assert tight.predictor.dispute_cutoff < loose.predictor.dispute_cutoff
    assert tight.dispute_coverage.rate >= loose.dispute_coverage.rate


def test_config_validation() -> None:
    for kwargs in (
        {"alpha_dispute": 0.0},
        {"alpha_clean": 1.0},
        {"alphas": (0.0,)},
        {"level": 1.0},
    ):
        with pytest.raises(ValueError, match="must be in"):
            ConformalConfig(**kwargs)


# ------------------------------------------------------------------ report


def test_report_artifacts(report: ConformalReport, tmp_path: Path) -> None:
    paths = write_artifacts(report, tmp_path / "out")
    text = paths["report"].read_text(encoding="utf-8")
    for heading in (
        "# Conformal prediction sets",
        "## Does the guarantee hold?",
        "## What a recall guarantee costs",
        "## Over time",
        "## Caveats",
    ):
        assert heading in text
    assert text == render_markdown(report)
    data = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert data["model"] == "logreg"
    assert len(data["frontier"]) == len(report.frontier)
    assert data["windows"]["test"]["rows"] == len(report.split.test)
    assert paths["figure"].name == FIGURE
    assert paths["figure"].stat().st_size > 5_000


# ------------------------------------------------------------------ CLI


@pytest.fixture(scope="module")
def features_csv(matrix: FeatureMatrix, tmp_path_factory: pytest.TempPathFactory) -> Path:
    ds = generate(GeneratorConfig(n_customers=4_000, days=730, seed=3))
    path = tmp_path_factory.mktemp("conformal") / "features.csv"
    build_features(ds).write_csv(path)
    return path


def test_cli_conformal_writes_artifacts(
    features_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "conformal"
    argv = [
        "conformal",
        "--features",
        str(features_csv),
        "--out",
        str(out),
        "--label-gap-days",
        str(GAP),
        "--resamples",
        "20",
    ]
    assert main(argv) == 0
    stdout = capsys.readouterr().out
    assert "shuffled control" in stdout
    assert "wrote" in stdout
    assert (out / "report.md").exists()
    assert (out / "conformal.json").exists()


def test_cli_conformal_reports_bad_input(features_csv: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as missing:
        main(["conformal", "--features", str(tmp_path / "nope.csv")])
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as short:  # default 120-day gaps leave no training window
        main(["conformal", "--features", str(features_csv), "--out", str(tmp_path / "o")])
    assert short.value.code == 2
    with pytest.raises(SystemExit) as bad_alpha:
        main(["conformal", "--features", str(features_csv), "--alpha-dispute", "2"])
    assert bad_alpha.value.code == 2


def test_cli_fail_on_undercoverage(
    features_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = [
        "conformal",
        "--features",
        str(features_csv),
        "--out",
        str(tmp_path / "o"),
        "--label-gap-days",
        str(GAP),
        "--resamples",
        "10",
        "--fail-on-undercoverage",
    ]
    rc = main(argv)
    assert rc in (0, 1)
    # Calibrating at the 0.999 level is impossible with so few disputes: the predictor is
    # trivial, covers everything, and can never be flagged.
    assert main([*argv, "--alpha-dispute", "0.001", "--alpha-clean", "0.001"]) == 0
