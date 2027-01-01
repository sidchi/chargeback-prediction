"""Rolling and adaptive conformal calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.conformal import (
    AdaptiveConfig,
    AdaptiveReport,
    Scheme,
    Stream,
    replay,
    run_adaptive,
)
from chargeback_prediction.conformal.adaptive_report import (
    FIGURE,
    caveats,
    render_markdown,
    to_json,
    write_artifacts,
)
from chargeback_prediction.features import build_feature_frame
from chargeback_prediction.modeling import FeatureMatrix
from chargeback_prediction.synthetic import GeneratorConfig, generate

DAY = 86_400.0
STEP = 30 * DAY
GAP = 60 * DAY
CAL = (0.0, 90 * DAY)
ORIGINS = tuple(150 * DAY + i * STEP for i in range(20))


def drifting_stream(shift_per_day: float, *, per_day: int = 40, seed: int = 0) -> Stream:
    """Clean scores creep upwards over time; disputes are a fifth of traffic."""
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(750), per_day)
    y = rng.random(days.size) < 0.2
    p = np.where(y, rng.beta(4, 6, days.size), rng.beta(2, 18, days.size))
    p = np.where(y, p, np.clip(p + shift_per_day * days, 0.0, 1.0))
    return Stream(p=p, y=y, stamps=(days * DAY).astype(np.float64))


def clean_coverage(stream: Stream, scheme: Scheme, gamma: float = 0.05) -> list[float]:
    steps = replay(
        stream,
        scheme,
        ORIGINS,
        step_seconds=STEP,
        label_gap_seconds=GAP,
        calibration=CAL,
        gamma=gamma,
    )
    return [float(s.sets.has_clean[~stream.y[s.rows]].mean()) for s in steps]


def run(stream: Stream, scheme: Scheme, **kwargs: float) -> tuple[list[float], list[float]]:
    steps = replay(
        stream,
        scheme,
        ORIGINS,
        step_seconds=STEP,
        label_gap_seconds=GAP,
        calibration=CAL,
        **kwargs,
    )
    return [s.q_clean for s in steps], [s.alpha_clean for s in steps]


def test_static_thresholds_never_move() -> None:
    q, alpha = run(drifting_stream(3e-4), Scheme.STATIC)
    assert len(set(q)) == 1
    assert set(alpha) == {0.10}


def test_every_scheme_starts_identically() -> None:
    stream = drifting_stream(3e-4)
    first = {run(stream, scheme)[0][0] for scheme in Scheme}
    assert len(first) == 1


@pytest.mark.parametrize("scheme", [Scheme.ROLLING, Scheme.ACI, Scheme.ROLLING_ACI])
def test_moving_thresholds_recover_coverage_lost_to_drift(scheme: Scheme) -> None:
    stream = drifting_stream(3e-4)
    static = clean_coverage(stream, Scheme.STATIC, gamma=0.2)
    moving = clean_coverage(stream, scheme, gamma=0.2)
    assert np.mean(static[-6:]) < 0.5
    assert np.mean(moving[-6:]) > np.mean(static[-6:]) + 0.2


def test_aci_holds_long_run_coverage_without_drift() -> None:
    covered = clean_coverage(drifting_stream(0.0), Scheme.ACI)
    assert np.mean(covered) == pytest.approx(0.90, abs=0.02)


def test_aci_lowers_alpha_after_under_coverage_and_waits_for_labels() -> None:
    _, alpha = run(drifting_stream(3e-4), Scheme.ACI)
    # Nothing issued at origin 0 has matured until origin - gap passes it, 3 origins on.
    assert alpha[:3] == [0.10] * 3
    assert alpha[3] != 0.10
    assert alpha[-1] < 0.10


def test_no_step_reads_labels_that_had_not_matured() -> None:
    """Flipping every label younger than origin - gap must not change that origin's sets."""
    stream = drifting_stream(3e-4)
    for scheme in Scheme:
        for i in (0, 7, 19):
            flipped = stream.y.copy()
            young = stream.stamps >= ORIGINS[i] - GAP
            flipped[young] = ~flipped[young]
            other = Stream(p=stream.p, y=flipped, stamps=stream.stamps)
            a, b = (
                replay(
                    s,
                    scheme,
                    ORIGINS[: i + 1],
                    step_seconds=STEP,
                    label_gap_seconds=GAP,
                    calibration=CAL,
                )[-1]
                for s in (stream, other)
            )
            assert (a.q_clean, a.q_dispute) == (b.q_clean, b.q_dispute)


def test_alpha_outside_unit_interval_means_everything_or_nothing() -> None:
    stream = drifting_stream(2e-3)  # drift so fast that ACI runs alpha below zero
    steps = replay(
        stream,
        Scheme.ACI,
        ORIGINS,
        step_seconds=STEP,
        label_gap_seconds=GAP,
        calibration=CAL,
        gamma=1.0,
    )
    below = [s for s in steps if s.alpha_clean <= 0]
    assert below
    assert all(math.isinf(s.q_clean) and s.sets.has_clean.all() for s in below)
    above = [s for s in steps if s.alpha_clean >= 1]
    assert all(not s.sets.has_clean.any() for s in above)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"alpha_clean": 0.0}, "alpha_clean"),
        ({"gamma": -0.1}, "gamma"),
        ({"calibration": (5 * DAY, 5 * DAY)}, "empty"),
        ({"origins": ()}, "origins"),
        ({"origins": (200 * DAY, 180 * DAY)}, "origins"),
        ({"origins": (100 * DAY,)}, "matured"),
        ({"step_seconds": 0.0}, "step"),
        ({"calibration": (-9 * DAY, -1 * DAY)}, "at least one dispute"),
    ],
)
def test_replay_validates(kwargs: dict[str, object], message: str) -> None:
    args: dict[str, object] = {
        "origins": ORIGINS,
        "step_seconds": STEP,
        "label_gap_seconds": GAP,
        "calibration": CAL,
    } | kwargs
    with pytest.raises(ValueError, match=message):
        replay(drifting_stream(0.0), Scheme.ACI, **args)  # type: ignore[arg-type]


def test_stream_validates() -> None:
    p, y = np.array([0.1, 0.2]), np.array([True, False])
    with pytest.raises(ValueError, match="sorted"):
        Stream(p=p, y=y, stamps=np.array([2.0, 1.0]))
    with pytest.raises(ValueError, match="equal length"):
        Stream(p=p, y=y, stamps=np.array([1.0]))
    with pytest.raises(ValueError, match="probabilities"):
        Stream(p=p * 20, y=y, stamps=np.array([1.0, 2.0]))


# ------------------------------------------------------------------ on generated data


@pytest.fixture(scope="module")
def matrix() -> FeatureMatrix:
    ds = generate(GeneratorConfig(n_customers=4_000, days=730, seed=3))
    return FeatureMatrix.from_frame(build_feature_frame(ds))


CONFIG = AdaptiveConfig(label_gap_days=30, n_resamples=20)


@pytest.fixture(scope="module")
def report(matrix: FeatureMatrix) -> AdaptiveReport:
    return run_adaptive(matrix, CONFIG)


def test_report_compares_every_scheme_on_the_same_charges(report: AdaptiveReport) -> None:
    assert [r.scheme for r in report.results] == list(Scheme)
    sizes = {tuple((w.n, w.disputes) for w in r.windows) for r in report.results}
    assert len(sizes) == 1
    assert report.result(Scheme.STATIC).vs_static_per_1k.estimate == 0.0
    assert {r.gamma for r in report.sensitivity} == {0.01, 0.2}
    assert report.first_feedback_window == 2
    assert report.train_end < report.calibration_start
    assert report.calibration_end < report.origins[0]


def test_artifacts(report: AdaptiveReport, tmp_path: Path) -> None:
    paths = write_artifacts(report, tmp_path)
    assert paths["figure"].name == FIGURE
    assert paths["figure"].stat().st_size > 10_000
    text = paths["report"].read_text(encoding="utf-8")
    assert text == render_markdown(report)
    assert "aci, γ = 0.2" in text
    assert json.loads(paths["metrics"].read_text()) == json.loads(json.dumps(to_json(report)))
    assert any("updates" in note for note in caveats(report))


def test_short_history_is_refused(matrix: FeatureMatrix) -> None:
    with pytest.raises(ValueError, match="history too short"):
        run_adaptive(matrix, AdaptiveConfig(min_train_days=700))


@pytest.mark.parametrize(
    "kwargs",
    [{"alpha_dispute": 1.0}, {"step_days": 0}, {"label_gap_days": -1}, {"gamma": -1.0}],
)
def test_config_validates(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        AdaptiveConfig(**kwargs)  # type: ignore[arg-type]


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    features = tmp_path / "features.csv"
    assert main(["generate", "--customers", "3000", "--days", "730", "--out", str(data)]) == 0
    assert main(["features", "--data", str(data), "--out", str(features)]) == 0
    out = tmp_path / "adaptive"
    argv = ["adaptive", "--features", str(features), "--out", str(out)]
    assert main([*argv, "--label-gap-days", "30", "--resamples", "20"]) == 0
    assert "rolling+aci" in capsys.readouterr().out
    assert (out / "report.md").exists()
    with pytest.raises(SystemExit):
        main(["adaptive", "--features", str(tmp_path / "missing.csv")])
    with pytest.raises(SystemExit):
        main([*argv, "--min-train-days", "700"])
