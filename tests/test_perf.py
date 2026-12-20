"""The benchmark harness: stats, budget parsing, budget checking and the ``cbp bench`` command."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.modeling import ModelKind
from chargeback_prediction.perf import (
    Budget,
    BudgetError,
    Case,
    FeatureTiming,
    LatencyBudget,
    LatencyStats,
    PerfConfig,
    PerfReport,
    RatioBudget,
    check_budget,
    load_budget,
    render_markdown,
    run_perf,
    write_artifacts,
)
from chargeback_prediction.perf.benchmark import Environment

BUDGET_FILE = Path(__file__).resolve().parents[1] / "perf" / "budget.toml"
SMALL = PerfConfig(customers=300, batch_sizes=(1, 50), repeats=3, warmup=1, feature_repeats=1)


def _stats(p50: float, p99: float) -> LatencyStats:
    return LatencyStats(n=10, p50_ms=p50, p90_ms=p99, p99_ms=p99, mean_ms=p50, max_ms=p99)


def _report(*, speedup: float = 6.0, diff: float = 0.0) -> PerfReport:
    return PerfReport(
        config=SMALL,
        environment=Environment.detect(),
        features=FeatureTiming(
            rows=1000, reference_ms=600.0, vectorized_ms=600.0 / speedup, max_abs_diff=diff
        ),
        cases=(
            Case("http.score", 100, _stats(10.0, 20.0)),
            Case("http.score_batch", 100, _stats(5.0, 9.0)),
        ),
    )


# ------------------------------------------------------------------------- stats


def test_latency_stats_from_seconds() -> None:
    stats = LatencyStats.from_seconds([0.001 * i for i in range(1, 101)])
    assert stats.n == 100
    assert stats.p50_ms == pytest.approx(50.5)
    assert stats.p99_ms == pytest.approx(99.01)
    assert stats.max_ms == pytest.approx(100.0)
    assert stats.mean_ms == pytest.approx(50.5)
    with pytest.raises(ValueError, match="no samples"):
        LatencyStats.from_seconds([])


def test_throughput_is_rows_over_median_latency() -> None:
    case = Case("core.score", 1000, _stats(p50=2.0, p99=3.0))
    assert case.rows_per_second == pytest.approx(500_000)


@pytest.mark.parametrize(
    "kwargs",
    [{"customers": 10}, {"batch_sizes": ()}, {"batch_sizes": (0,)}, {"repeats": 1}, {"warmup": -1}],
)
def test_config_validates(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"customers|batch_sizes|repeats"):
        PerfConfig(**kwargs)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- budgets


def test_committed_budget_loads_and_names_only_measured_cases() -> None:
    budget = load_budget(BUDGET_FILE)
    assert budget.min_feature_speedup
    assert budget.min_feature_speedup > 1
    default_sizes = set(PerfConfig().batch_sizes)
    assert budget.latency
    assert {b.batch_size for b in budget.latency} <= default_sizes
    assert {b.batch_size for b in budget.ratios} <= default_sizes


def test_budget_passes_and_fails_per_limit() -> None:
    report = _report()
    generous = Budget(
        min_feature_speedup=3.0,
        latency=(LatencyBudget("http.score_batch", 100, 50.0),),
        ratios=(RatioBudget("http.score_batch", "http.score", 100, 0.75),),
    )
    assert check_budget(report, generous) == ()

    tight = Budget(
        min_feature_speedup=8.0,
        latency=(LatencyBudget("http.score_batch", 100, 8.0),),
        ratios=(RatioBudget("http.score_batch", "http.score", 100, 0.4),),
    )
    messages = [str(v) for v in check_budget(report, tight)]
    assert len(messages) == 3
    assert any("speedup" in m and "6.00x" in m and ">= 8x" in m for m in messages)
    assert any("p99" in m and "9.0 ms" in m and "8 ms" in m for m in messages)
    assert any("p50 ratio" in m and "0.50" in m for m in messages)


def test_feature_mismatch_is_a_violation_even_without_limits() -> None:
    (violation,) = check_budget(_report(diff=0.5), Budget())
    assert "vectorised vs. reference" in str(violation)


def test_budget_for_an_unmeasured_case_fails_instead_of_passing_silently() -> None:
    budget = Budget(
        latency=(LatencyBudget("http.score_batch", 7777, 1.0),),
        ratios=(RatioBudget("http.score_batch", "http.score", 7777, 1.0),),
    )
    violations = check_budget(_report(), budget)
    assert len(violations) == 2
    assert all("not measured" in str(v) for v in violations)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[feature]\nmin_speedup = 2\n", "unknown keys"),
        ("[features]\nmin_speed = 2\n", "unknown keys"),
        ("[features]\nmin_speedup = -1\n", "min_speedup must be a positive"),
        ("[[latency]]\ncase = 'nope'\nbatch_size = 1\np99_ms = 5\n", "must be one of"),
        ("[[latency]]\ncase = 'core.score'\nbatch_size = 1\n", "positive integer batch_size"),
        ("[[latency]]\ncase = 'core.score'\nbatch_size = 1.5\np99_ms = 5\n", "positive integer"),
        ("[[latency]]\ncase = 'core.score'\nbatch_size = 1\np99_ms = 5\nextra = 1\n", "unknown"),
        ("[[ratio]]\ncase = 'core.score'\nover = 'core.score'\nbatch_size = 1\n", "max_p50_ratio"),
        ("[[ratio]]\ncase = 'core.score'\nover = 'x'\nbatch_size = 1\nmax_p50_ratio = 1\n", "over"),
        ("not toml [", "budget.toml"),
    ],
)
def test_malformed_budgets_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "budget.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(BudgetError, match=message):
        load_budget(path)


# ------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def measured() -> PerfReport:
    return run_perf(SMALL)


def test_run_perf_measures_every_case(measured: PerfReport) -> None:
    names = {(c.name, c.batch_size) for c in measured.cases}
    assert names == {
        (name, n) for name in ("core.score", "http.score", "http.score_batch") for n in (1, 50)
    }
    assert all(
        c.stats.n == SMALL.repeats and c.stats.p99_ms >= c.stats.p50_ms for c in measured.cases
    )
    assert measured.features.max_abs_diff < 1e-9
    assert measured.features.vectorized_ms < measured.features.reference_ms


def test_http_cases_can_be_skipped() -> None:
    report = run_perf(replace(SMALL, batch_sizes=(10,), http=False))
    assert {c.name for c in report.cases} == {"core.score"}


def test_batch_sizes_above_an_endpoints_limit_skip_that_endpoint() -> None:
    report = run_perf(replace(SMALL, batch_sizes=(1_001,), repeats=2, warmup=0))
    assert {c.name for c in report.cases} == {"core.score", "http.score_batch"}


def test_report_renders_and_writes(measured: PerfReport, tmp_path: Path) -> None:
    text = render_markdown(measured)
    assert "## Batch feature pipeline" in text
    assert "| `http.score_batch` | 50 |" in text
    assert "No budget was supplied." in text
    paths = write_artifacts(measured, tmp_path / "perf")
    assert paths["report"].read_text(encoding="utf-8") == text
    assert '"speedup"' in paths["json"].read_text(encoding="utf-8")


def test_missed_budget_is_listed_in_the_report() -> None:
    report = replace(
        _report(),
        budget=Budget(min_feature_speedup=99.0),
        violations=check_budget(_report(), Budget(min_feature_speedup=99.0)),
    )
    text = render_markdown(report)
    assert "**Budget missed:**" in text
    assert "vectorised speedup" in text


# --------------------------------------------------------------------------- CLI


def _bench(
    tmp_path: Path, budget: str | None, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str]:
    argv = [
        "bench", "--customers", "300", "--batch-sizes", "1", "20", "--repeats", "3",
        "--warmup", "1", "--out", str(tmp_path / "out"),
    ]  # fmt: skip
    if budget is not None:
        path = tmp_path / "budget.toml"
        path.write_text(budget, encoding="utf-8")
        argv += ["--budget", str(path)]
    code = main(argv)
    return code, capsys.readouterr().out


def test_cli_without_a_budget_reports_and_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _bench(tmp_path, None, capsys)
    assert code == 0
    assert "http.score_batch" in out
    assert "budget met" not in out
    assert "BUDGET MISSED" not in out
    assert (tmp_path / "out" / "report.md").exists()


def test_cli_exits_non_zero_when_the_budget_is_missed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    impossible = "[[latency]]\ncase = 'core.score'\nbatch_size = 20\np99_ms = 0.000001\n"
    code, out = _bench(tmp_path, impossible, capsys)
    assert code == 1
    assert "BUDGET MISSED" in out
    assert "core.score @ 20 rows" in out


def test_cli_exits_zero_when_the_budget_is_met(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    easy = (
        "[features]\nmin_speedup = 1.01\n"
        "[[latency]]\ncase = 'core.score'\nbatch_size = 20\np99_ms = 60000\n"
    )
    code, out = _bench(tmp_path, easy, capsys)
    assert code == 0
    assert "budget met" in out


def test_cli_rejects_bad_arguments(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["bench", "--budget", str(tmp_path / "missing.toml")])
    with pytest.raises(SystemExit):
        main(["bench", "--customers", "5"])
    bad = tmp_path / "bad.toml"
    bad.write_text("[nope]\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["bench", "--budget", str(bad)])


def test_model_choices_are_the_registered_kinds() -> None:
    assert ModelKind.LOGREG.value == PerfConfig().model.value
