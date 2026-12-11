from __future__ import annotations

import dataclasses
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.early_warning import (
    DEFAULT_PROGRAMMES,
    ECM,
    HECM,
    VAMP,
    BacktestResult,
    DelayDistribution,
    Forecast,
    ForecastConfig,
    History,
    Month,
    Programme,
    actual,
    backtest,
    forecast,
    origins,
    to_days,
)
from chargeback_prediction.early_warning.forecast import cohort_dispersion
from chargeback_prediction.early_warning.report import (
    FIGURE,
    headline,
    render_markdown,
    to_json,
)
from chargeback_prediction.monitoring import Status
from chargeback_prediction.synthetic import GeneratorConfig, generate, write_dataset
from chargeback_prediction.synthetic.generator import SyntheticDataset

AS_OF = datetime(2026, 3, 1, tzinfo=UTC)
CONFIG = ForecastConfig(n_sims=4_000, min_training_disputes=20)


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(GeneratorConfig(n_customers=3_000, seed=5))


@pytest.fixture(scope="module")
def history(dataset: SyntheticDataset) -> History:
    return History.from_dataset(dataset)


@pytest.fixture(scope="module")
def result(history: History) -> Forecast:
    return forecast(history, AS_OF, CONFIG)


@pytest.fixture(scope="module")
def replayed(history: History) -> BacktestResult:
    return backtest(history, CONFIG)


# ---------------------------------------------------------------- programmes and calendar


@pytest.mark.parametrize(
    ("programme", "count", "transactions", "identified"),
    [
        (ECM, 150, 10_000, True),  # exactly 150 bps
        (ECM, 149, 10_000, False),  # ratio short
        (ECM, 99, 1_000, False),  # ratio far over, count floor not met
        (ECM, 100, 0, False),
        (HECM, 299, 5_000, False),
        (HECM, 300, 10_000, True),
        (VAMP, 1_499, 50_000, False),
        (VAMP, 1_500, 100_000, True),
    ],
)
def test_identification_needs_ratio_and_count(
    programme: Programme, count: int, transactions: int, identified: bool
) -> None:
    assert programme.identifies(count, transactions) is identified


@pytest.mark.parametrize("programme", DEFAULT_PROGRAMMES)
@pytest.mark.parametrize("transactions", [1, 999, 10_000, 33_333, 200_000])
def test_trigger_count_is_the_smallest_identifying_count(
    programme: Programme, transactions: int
) -> None:
    trigger = programme.trigger_count(transactions)
    assert programme.identifies(trigger, transactions)
    assert not programme.identifies(trigger - 1, transactions)


@pytest.mark.parametrize(
    "change",
    [{"ratio_threshold": 0.0}, {"min_count": -1}, {"denominator_lag_months": 2}],
)
def test_programme_validation(change: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must"):
        dataclasses.replace(ECM, **change)  # type: ignore[arg-type]


def test_month_arithmetic_crosses_years() -> None:
    december = Month(2026, 12)
    assert december.shift(1) == Month(2027, 1)
    assert december.shift(-12) == Month(2025, 12)
    assert december.end == datetime(2027, 1, 1, tzinfo=UTC)
    assert Month.of(datetime(2026, 12, 31, 23, 59, tzinfo=UTC)) == december
    assert str(Month(2027, 1)) == "2027-01"
    with pytest.raises(ValueError, match="month"):
        Month(2026, 13)


# ---------------------------------------------------------------- delay distribution


def test_delay_cdf_runs_from_zero_to_one() -> None:
    delay = DelayDistribution.fit(np.array([40.0, 10.0, 20.0, 30.0]))
    ages = np.array([-5.0, 0.0, 10.0, 25.0, 40.0, 500.0])
    assert delay.cdf(ages) == pytest.approx([0.0, 0.0, 0.25, 0.625, 1.0, 1.0])


def test_surviving_without_a_dispute_lowers_the_remaining_risk() -> None:
    delay = DelayDistribution.fit(np.arange(1.0, 101.0))
    p = np.array([0.4, 0.4])
    age_now = np.array([0.0, 50.0])
    remaining = delay.arrival_between(p, age_now, age_now, np.array([100.0, 100.0]))
    # New charge: the whole 0.4. Half-way through with nothing filed: 0.2 / (1 - 0.2).
    assert remaining == pytest.approx([0.4, 0.25])


def test_certain_dispute_already_due_has_no_remaining_risk() -> None:
    delay = DelayDistribution.fit(np.array([10.0]))
    one = np.array([1.0])
    assert delay.arrival_between(one, one * 20, one * 20, one * 30) == pytest.approx([0.0])


@pytest.mark.parametrize("bad", [[], [-1.0], [float("inf")]])
def test_delay_validation(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="delay"):
        DelayDistribution.fit(np.array(bad))


def test_cohort_dispersion_is_zero_for_even_misses_and_positive_for_uneven_ones() -> None:
    cohort = np.repeat(np.arange(4), 1_000)
    expected = np.full(4_000, 0.1)
    even = np.tile(np.arange(1_000) < 80, 4)  # every cohort 80 of 100 expected
    uneven = np.concatenate([np.arange(1_000) < n for n in (40, 160, 50, 150)])
    assert cohort_dispersion(even, expected, cohort) == 0.0
    assert cohort_dispersion(uneven, expected, cohort) > 0.4
    assert cohort_dispersion(even, expected / 100, cohort) == 0.0  # cohorts too small


# ---------------------------------------------------------------- point in time


def test_known_at_hides_later_charges_and_later_disputes(history: History) -> None:
    known = history.known_at(AS_OF)
    now = to_days(AS_OF)
    assert 0 < len(known) < len(history)
    assert known.created.max() < now
    assert known.filed[np.isfinite(known.filed)].max() < now
    assert not known.fraud[~np.isfinite(known.filed)].any()
    assert known.observed_until == AS_OF


def test_forecast_does_not_depend_on_anything_after_the_as_of_date(
    dataset: SyntheticDataset, result: Forecast
) -> None:
    truncated = dataclasses.replace(
        dataset,
        transactions=tuple(t for t in dataset.transactions if t.created_at < AS_OF),
        disputes=tuple(d for d in dataset.disputes if d.filed_at < AS_OF),
        card_updates=tuple(u for u in dataset.card_updates if u.updated_at < AS_OF),
    )
    history = History.from_dataset(truncated)
    assert forecast(history, history.observed_until, CONFIG).training_rows > 0
    as_known = dataclasses.replace(history, observed_until=AS_OF)
    assert forecast(as_known, AS_OF, CONFIG) == result


# ---------------------------------------------------------------- forecast


def test_forecast_covers_each_programme_and_month(result: Forecast) -> None:
    assert [str(m.month) for m in result.for_programme(ECM.key)] == [
        "2026-03",
        "2026-04",
        "2026-05",
    ]
    assert [m.horizon for m in result.for_programme(VAMP.key)] == [1, 2, 3]
    for m in result.months:
        assert m.count.low <= m.count.median <= m.count.high
        assert m.ratio.low <= m.ratio.median <= m.ratio.high
        assert 0.0 <= m.probability <= m.early_probability <= 1.0
        assert 0.0 <= m.booked_share <= 1.0


def test_more_of_a_nearer_month_is_already_booked(result: Forecast) -> None:
    shares = [m.booked_share for m in result.for_programme(ECM.key)]
    assert shares == sorted(shares, reverse=True)
    assert shares[0] > 0.8
    assert shares[-1] < 0.6


def test_mastercard_divides_by_the_previous_month(history: History, result: Forecast) -> None:
    first = result.for_programme(ECM.key)[0]
    february = (history.created >= to_days(Month(2026, 2).start)) & (
        history.created < to_days(AS_OF)
    )
    settled = int((february & ~history.visa).sum())
    # February is complete at 1 March, so March's denominator is known exactly.
    assert first.transactions.low == first.transactions.high == settled
    visa = result.for_programme(VAMP.key)[0]
    assert visa.transactions.low < visa.transactions.high


def test_visa_counts_fraud_reports_on_top_of_disputes(history: History) -> None:
    without = forecast(
        history, AS_OF, dataclasses.replace(CONFIG, fraud_reports_per_fraud_dispute=0.0)
    )
    with_reports = forecast(history, AS_OF, CONFIG)
    assert (
        with_reports.for_programme(VAMP.key)[1].count.median
        > without.for_programme(VAMP.key)[1].count.median
    )
    month = Month(2026, 2)
    visa = actual(history, VAMP, month, 1.0)
    assert visa.count > actual(history, VAMP, month, 0.0).count


def test_mid_month_forecast_counts_what_has_already_arrived(history: History) -> None:
    mid = datetime(2026, 3, 20, tzinfo=UTC)
    current = forecast(history, mid, CONFIG).for_programme(ECM.key)[0]
    on_mc = history.known_at(mid)
    arrived = (~on_mc.visa) & (on_mc.filed >= to_days(Month(2026, 3).start))
    assert current.arrived == int((arrived & np.isfinite(on_mc.filed)).sum()) > 0
    assert current.count.low >= current.arrived


def test_statuses_follow_the_probabilities(history: History) -> None:
    def run(ratio: float) -> Forecast:
        programme = dataclasses.replace(ECM, ratio_threshold=ratio, min_count=1)
        return forecast(history, AS_OF, dataclasses.replace(CONFIG, programmes=(programme,)))

    easy, hard = run(0.001), run(0.5)
    assert easy.status is Status.ALERT
    assert all(m.probability > 0.99 and m.headroom < 0 for m in easy.months)
    assert hard.status is Status.OK
    assert all(m.probability == 0.0 and m.headroom > 0 for m in hard.months)
    median = run(0.001).months[0].ratio.median
    near = run(median * 1.15)  # under the line, but past 80 % of it
    assert near.months[0].status is Status.WARN
    assert "close to identifying" in headline(near) or "likely to identify" in headline(near)
    assert "No programme" in headline(hard)
    assert "likely to identify" in headline(easy)


def test_the_multiplier_follows_the_arrivals_on_recent_charges(history: History) -> None:
    def constant(level: float, config: ForecastConfig = CONFIG) -> Forecast:
        def scorer(train: History, rows: History) -> npt.NDArray[np.float64]:
            return np.full(len(rows), level)

        return forecast(history, AS_OF, config, scorer)

    def gap(config: ForecastConfig) -> float:
        high, low = (constant(p, config).for_programme(ECM.key)[1] for p in (0.05, 0.005))
        return high.count.median / low.count.median

    assert constant(0.005).multiplier > 1.0 > constant(0.05).multiplier
    # Two scorers a factor of ten apart: correcting pulls their forecasts together.
    assert gap(dataclasses.replace(CONFIG, recalibrate=False)) > 6.0
    assert gap(CONFIG) < 3.0
    off = forecast(history, AS_OF, dataclasses.replace(CONFIG, recalibrate=False))
    assert off.multiplier == 1.0


def test_forecast_is_deterministic(history: History, result: Forecast) -> None:
    assert forecast(history, AS_OF, CONFIG) == result


def test_default_as_of_is_the_end_of_the_data(history: History) -> None:
    latest = forecast(history, config=CONFIG)
    assert latest.as_of - history.observed_until == timedelta(seconds=1)


@pytest.mark.parametrize(
    ("as_of", "message"),
    [
        (datetime(2025, 3, 1, tzinfo=UTC), "matured charges"),
        (datetime(2030, 1, 1, tzinfo=UTC), "after the data ends"),
    ],
)
def test_forecast_rejects_dates_it_cannot_forecast_from(
    history: History, as_of: datetime, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        forecast(history, as_of, CONFIG)


@pytest.mark.parametrize(
    "change",
    [
        {"programmes": ()},
        {"horizon_months": 0},
        {"interval": 1.0},
        {"warn_probability": 0.9},
        {"early_fraction": 0.0},
        {"prior_disputes": 0.0},
        {"n_sims": 0},
        {"label_gap_days": 0},
        {"cohort_days": 0},
        {"volume_window_days": 0},
        {"min_training_disputes": 0},
        {"fraud_reports_per_fraud_dispute": 1.5},
    ],
)
def test_config_validation(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"must|need|at least"):
        ForecastConfig(**change)  # type: ignore[arg-type]


# ---------------------------------------------------------------- backtest


def test_origins_need_matured_history_and_a_complete_month(history: History) -> None:
    months = origins(history, 120, 180)
    assert months[0].start - timedelta(days=300) >= datetime(2025, 1, 1, tzinfo=UTC)
    assert months[-1].end <= history.observed_until
    assert [m.shift(1) for m in months[:-1]] == list(months[1:])


def test_backtest_scores_only_completed_months(history: History, replayed: BacktestResult) -> None:
    assert all(r.month.end <= history.observed_until for r in replayed.replays)
    assert all(r.month == r.origin.shift(r.horizon - 1) for r in replayed.replays)
    assert all(r.persistence.transactions > 0 for r in replayed.replays)
    for s in replayed.scores:
        assert s.months > 0
        assert 0.0 <= s.coverage <= 1.0
        assert s.alerted <= s.warned <= s.identified
        assert math.isfinite(s.error_bps)


def test_score_based_forecast_beats_persistence_two_months_ahead(
    replayed: BacktestResult,
) -> None:
    """The point of the module, checked on a fixed seed with room to spare."""
    two = [s for s in replayed.scores if s.horizon == 2 and s.programme in (VAMP, ECM)]
    assert sum(s.error_bps for s in two) < sum(s.persistence_error_bps for s in two)


def test_backtest_needs_enough_history(history: History) -> None:
    with pytest.raises(ValueError, match="too short"):
        backtest(history, CONFIG, min_train_days=2_000)


# ---------------------------------------------------------------- report and CLI


def test_report_states_the_forecast_and_the_assumptions(
    result: Forecast, replayed: BacktestResult
) -> None:
    text = render_markdown(result, replayed, CONFIG)
    for expected in ("Mastercard ECM", "Visa VAMP", "previous month", "Persistence", "bps"):
        assert expected in text
    assert "## Backtest" not in render_markdown(result, None, CONFIG)
    payload = json.loads(json.dumps(to_json(result, replayed, CONFIG)))
    assert len(payload["months"]) == 9
    assert payload["backtest"]["scores"]
    assert "backtest" not in to_json(result, None, CONFIG)


def test_cli_writes_artifacts_and_sets_the_exit_code(
    dataset: SyntheticDataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, out = tmp_path / "data", tmp_path / "out"
    write_dataset(dataset, data)
    args = ["early-warning", "--data", str(data), "--out", str(out), "--as-of", "2026-05-01"]
    forced = ["--threshold", "mastercard_ecm=1:1", "--fail-on", "alert"]
    assert main([*args, *forced]) == 1
    assert "Mastercard ECM" in capsys.readouterr().out
    assert (out / FIGURE).stat().st_size > 0
    payload = json.loads((out / "early_warning.json").read_text())
    # The backtest of a past as-of date stops at that date.
    assert max(payload["backtest"]["origins"]) < "2026-05"
    assert main([*args, "--no-backtest", "--no-recalibrate"]) == 0
    programmes = {m["programme"] for m in payload["months"]}
    assert programmes == {p.key for p in DEFAULT_PROGRAMMES}


@pytest.mark.parametrize(
    "extra",
    [["--threshold", "amex=1:1"], ["--threshold", "visa_vamp=oops"], ["--horizon", "0"]],
)
def test_cli_rejects_bad_arguments(
    dataset: SyntheticDataset, tmp_path: Path, extra: list[str]
) -> None:
    write_dataset(dataset, tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["early-warning", "--data", str(tmp_path), *extra])
    assert exc.value.code == 2


def test_cli_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["early-warning", "--data", str(tmp_path / "nowhere")])
    assert "cbp generate" in capsys.readouterr().err
