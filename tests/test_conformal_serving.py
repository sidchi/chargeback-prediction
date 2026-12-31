"""Conformal sets stored in the registry, served by the API and tracked by the monitor."""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chargeback_prediction.cli import main
from chargeback_prediction.conformal import ConformalCalibration, ConformalPredictor
from chargeback_prediction.features import FEATURE_NAMES
from chargeback_prediction.features.online import OnlineFeatureStore
from chargeback_prediction.modeling import FeatureMatrix, predict_risk
from chargeback_prediction.monitoring import MonitorConfig, Status
from chargeback_prediction.monitoring.coverage import (
    coverage_check,
    monitor_coverage,
    render_markdown,
    summary_lines,
    to_json,
)
from chargeback_prediction.registry import IntegrityError, ModelRegistry, RegistryError
from chargeback_prediction.service import Scorer, create_app

T0 = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("conformal-serving")
    data, feats, models = root / "data", root / "features.csv", root / "models"
    assert main(["generate", "--customers", "2500", "--seed", "5", "--out", str(data)]) == 0
    assert main(["features", "--data", str(data), "--out", str(feats)]) == 0
    assert main(["train", "--features", str(feats), "--out", str(models)]) == 0
    return {"features": feats, "models": models}


@pytest.fixture(scope="module")
def matrix(pipeline: dict[str, Path]) -> FeatureMatrix:
    return FeatureMatrix.read_csv(pipeline["features"])


def _register(root: Path, pipeline: dict[str, Path], *kinds: str) -> ModelRegistry:
    for kind in kinds or ("logreg",):
        args = ["registry", "register", "--registry", str(root), "--model", kind]
        assert main([*args, "--models", str(pipeline["models"])]) == 0
    return ModelRegistry(root)


def _calibrate(root: Path, pipeline: dict[str, Path], *extra: str) -> int:
    args = ["registry", "calibrate", "--registry", str(root)]
    return main([*args, "--features", str(pipeline["features"]), *extra])


def _halfway(registry: ModelRegistry, matrix: FeatureMatrix) -> datetime:
    """A date that splits the matured, post-training rows into two non-empty halves."""
    champion = registry.champion()
    assert champion is not None
    later = [
        t
        for t, m in zip(matrix.created_at, matrix.mature, strict=True)
        if m and t >= champion.window.cutoff
    ]
    return later[len(later) // 2].replace(hour=0, minute=0, second=0, microsecond=0)


@pytest.fixture(scope="module")
def calibrated(
    tmp_path_factory: pytest.TempPathFactory,
    pipeline: dict[str, Path],
    matrix: FeatureMatrix,
) -> ModelRegistry:
    root = tmp_path_factory.mktemp("calibrated")
    registry = _register(root, pipeline)
    until = _halfway(registry, matrix)
    assert _calibrate(root, pipeline, "--until", f"{until:%Y-%m-%d}") == 0
    return registry


def _scorer(registry: ModelRegistry, pipeline: dict[str, Path]) -> Scorer:
    champion = registry.champion()
    assert champion is not None
    return Scorer.from_registry(registry, pipeline["features"], champion, background_size=50)


# ----------------------------------------------------------------- calibration


def test_calibration_uses_only_matured_unseen_rows(
    calibrated: ModelRegistry, matrix: FeatureMatrix
) -> None:
    champion = calibrated.champion()
    assert champion is not None
    cal = calibrated.calibration(champion.version)
    assert cal is not None
    assert cal.start == champion.window.cutoff
    used = np.array([cal.start <= t < cal.end for t in matrix.created_at]) & matrix.mature
    p = cal.predictor
    assert (p.n_dispute, p.n_clean) == (int(matrix.y[used].sum()), int((~matrix.y[used]).sum()))
    # The thresholds are exactly a fit of the registered model on those rows.
    window = matrix.subset(used)
    model = calibrated.load(champion.version)
    assert ConformalPredictor.fit(predict_risk(model, window.X), window.y) == p
    assert cal.calibration_id.startswith("cal@")
    assert ConformalCalibration.from_dict(json.loads(json.dumps(cal.to_dict()))) == cal


def test_recalibrating_appends_and_is_idempotent(
    tmp_path: Path, pipeline: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    registry = _register(tmp_path, pipeline)
    assert _calibrate(tmp_path, pipeline) == 0
    first = registry.calibration("v0001")
    assert _calibrate(tmp_path, pipeline) == 0
    assert "unchanged v0001" in capsys.readouterr().out
    assert _calibrate(tmp_path, pipeline, "--alpha-dispute", "0.3") == 0
    second = registry.calibration("v0001")
    assert first is not None
    assert second is not None
    assert second.calibration_id != first.calibration_id
    assert second.predictor.dispute_cutoff >= first.predictor.dispute_cutoff
    files = sorted((tmp_path / "versions" / "v0001" / "calibrations").iterdir())
    assert [f.name for f in files] == ["0001.json", "0002.json"]
    logged = [e for e in registry.events() if e["event"] == "calibrate"]
    assert [e["calibration_id"] for e in logged] == [first.calibration_id, second.calibration_id]

    assert main(["registry", "list", "--registry", str(tmp_path)]) == 0
    assert second.calibration_id in capsys.readouterr().out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--since", "2020-01-01"), "cannot start before the end of training"),
        (("--since", "2030-01-01", "--until", "2029-01-01"), "window is empty"),
        (("--since", "2030-01-01"), "at least one dispute"),
        (("--version", "v0042"), "no model version"),
        (("--features", "nope.csv"), "not found"),
    ],
)
def test_calibrate_refuses_bad_windows(
    tmp_path: Path,
    pipeline: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
    message: str,
) -> None:
    registry = _register(tmp_path, pipeline)
    with pytest.raises(SystemExit):
        _calibrate(tmp_path, pipeline, *extra)
    assert message in capsys.readouterr().err
    assert registry.calibration("v0001") is None


def test_calibrate_needs_a_champion(
    tmp_path: Path, pipeline: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _calibrate(tmp_path, pipeline)
    assert "no champion" in capsys.readouterr().err


def test_thresholds_cannot_move_to_another_artifact(
    tmp_path: Path, pipeline: dict[str, Path]
) -> None:
    registry = _register(tmp_path, pipeline, "logreg", "gbm")
    assert _calibrate(tmp_path, pipeline) == 0
    cal = registry.calibration("v0001")
    assert cal is not None
    with pytest.raises(IntegrityError, match="not fitted"):
        registry.add_calibration("v0002", cal)
    source = tmp_path / "versions" / "v0001" / "calibrations"
    source.rename(tmp_path / "versions" / "v0002" / "calibrations")
    with pytest.raises(IntegrityError, match="fitted for artifact"):
        registry.calibration("v0002")
    with pytest.raises(RegistryError):
        registry.calibration("v0009")


def test_champion_changes_warn_when_sets_would_disappear(
    tmp_path: Path, pipeline: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _register(tmp_path, pipeline, "logreg", "gbm")
    assert _calibrate(tmp_path, pipeline) == 0
    capsys.readouterr()
    promote = ["registry", "promote", "--registry", str(tmp_path), "--force", "--resamples", "50"]
    assert main([*promote, "--features", str(pipeline["features"])]) == 0
    assert "v0002 has no conformal calibration" in capsys.readouterr().out
    assert main(["registry", "rollback", "--registry", str(tmp_path)]) == 0
    assert "no conformal calibration" not in capsys.readouterr().out


def test_tiny_window_warns_that_a_label_is_always_included(
    tmp_path: Path, pipeline: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    registry = _register(tmp_path, pipeline)
    assert _calibrate(tmp_path, pipeline, "--alpha-dispute", "0.001") == 0
    assert "warning: too few calibration rows" in capsys.readouterr().out
    cal = registry.calibration("v0001")
    assert cal is not None
    assert math.isinf(cal.predictor.q_dispute)
    assert cal.to_dict()["q_dispute"] is None  # no non-standard "Infinity" in the JSON
    assert registry.calibration("v0001") == cal


# ----------------------------------------------------------------- service


def test_every_scoring_endpoint_returns_the_set_and_band(
    calibrated: ModelRegistry, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    scorer = _scorer(calibrated, pipeline)
    cal = scorer.calibration
    assert cal is not None
    n = 400
    features = [dict(zip(FEATURE_NAMES, row, strict=True)) for row in matrix.X[-n:].tolist()]
    ids = [f"t{i}" for i in range(n)]
    with TestClient(create_app(scorer)) as client:
        single = client.post(
            "/v1/score",
            json={
                "transactions": [
                    {"transaction_id": i, "features": f} for i, f in zip(ids, features, strict=True)
                ]
            },
        ).json()
        bulk = client.post(
            "/v1/score:batch",
            json={
                "columns": list(FEATURE_NAMES),
                "transaction_ids": ids,
                "rows": matrix.X[-n:].tolist(),
            },
        ).json()
        info = client.get("/v1/model").json()["conformal"]

    assert info == single["conformal"] == bulk["conformal"]
    assert info["calibration_id"] == cal.calibration_id
    assert [r["band"] for r in single["results"]] == bulk["bands"]
    assert [r["prediction_set"] for r in single["results"]] == bulk["prediction_sets"]
    seen = set()
    for r in single["results"]:
        p = r["probability"]
        expected = [
            label
            for label, included in (
                ("clean", p <= cal.predictor.q_clean),
                ("dispute", 1.0 - p <= cal.predictor.q_dispute),
            )
            if included
        ]
        assert r["prediction_set"] == expected
        bands: dict[tuple[str, ...], str] = {("clean",): "approve", ("dispute",): "block"}
        band = bands.get(tuple(expected), "review")
        assert r["band"] == band
        seen.add(band)
    assert len(seen) > 1


def test_uncalibrated_models_serve_null_sets(
    tmp_path: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    scorer = _scorer(_register(tmp_path, pipeline), pipeline)
    assert scorer.decide(np.array([0.5])) == [(None, None)]
    with TestClient(create_app(scorer)) as client:
        body = client.post(
            "/v1/score:batch",
            json={
                "columns": list(FEATURE_NAMES),
                "transaction_ids": ["a"],
                "rows": matrix.X[:1].tolist(),
            },
        ).json()
    assert (body["conformal"], body["bands"], body["prediction_sets"]) == (None, None, None)


# ----------------------------------------------------------------- coverage


def _check(covered: int, n: int, *, n_cal: int = 100_000, target: float = 0.9) -> Status:
    hits = np.arange(n) < covered
    return coverage_check(
        "dispute", hits, target=target, n_calibration=n_cal, config=MonitorConfig()
    ).status


def test_shortfall_status_thresholds() -> None:
    assert _check(900, 1_000) is Status.OK
    assert _check(1_000, 1_000) is Status.OK  # over-coverage breaks no promise
    assert _check(877, 1_000) is Status.WARN  # z = 2.4
    assert _check(860, 1_000) is Status.ALERT  # z = 4.2
    assert _check(5, 19) is Status.PENDING
    assert _check(0, 0) is Status.PENDING


def test_a_small_calibration_set_widens_the_tolerance() -> None:
    assert _check(860, 1_000) is Status.ALERT
    assert _check(860, 1_000, n_cal=100) is Status.OK


def test_false_alarms_stay_rare_on_exchangeable_data() -> None:
    """Fit and test on independent draws of one distribution: the guarantee holds, so a
    warning is a false alarm. Without the calibration term this rate is several times higher."""
    rng = np.random.default_rng(0)
    trials, alarms, naive = 400, 0, 0
    for _ in range(trials):
        p = rng.beta(1, 20, size=4_000)
        y = rng.random(p.size) < p
        cal, new = slice(0, 2_000), slice(2_000, None)
        predictor = ConformalPredictor.fit(p[cal], y[cal])
        hits = predictor.sets(p[new]).covers(y[new])[y[new]]
        for n_cal, counter in ((predictor.n_dispute, "full"), (10**9, "naive")):
            status = coverage_check(
                "dispute", hits, target=0.9, n_calibration=n_cal, config=MonitorConfig()
            ).status
            alarmed = status >= Status.WARN
            if counter == "full":
                alarms += alarmed
            else:
                naive += alarmed
    assert alarms / trials < 0.05
    assert naive > 2 * alarms


def test_coverage_counts_only_matured_post_calibration_rows(
    calibrated: ModelRegistry, matrix: FeatureMatrix
) -> None:
    champion = calibrated.champion()
    assert champion is not None
    cal = calibrated.calibration(champion.version)
    assert cal is not None
    model = calibrated.load(champion.version)
    report = monitor_coverage(model, matrix, cal, monitored_from=champion.window.cutoff)

    after = np.array([t >= cal.end for t in matrix.created_at])
    assert report.pooled is not None
    assert report.pooled.rows == int((after & matrix.mature).sum())
    assert report.pending_rows == int((after & ~matrix.mature).sum())
    assert sum(w.rows for w in report.windows) == report.pooled.rows
    assert sum(w.dispute.n for w in report.windows) == report.pooled.dispute.n
    assert report.status >= Status.OK
    assert "| all |" in render_markdown(report)
    assert to_json(report)["pooled"]["rows"] == report.pooled.rows
    assert summary_lines(report)[-1].strip().startswith("all")


def test_coverage_is_pending_until_labels_mature(
    calibrated: ModelRegistry, matrix: FeatureMatrix
) -> None:
    champion = calibrated.champion()
    assert champion is not None
    cal = calibrated.calibration(champion.version)
    assert cal is not None
    late = dataclasses.replace(cal, end=matrix.created_at[-1] - timedelta(days=30))
    model = calibrated.load(champion.version)
    report = monitor_coverage(model, matrix, late, monitored_from=champion.window.cutoff)
    assert report.pooled is None
    assert report.status is Status.PENDING
    assert report.pending_rows > 0
    assert "Pending" in render_markdown(report)
    assert "pending" in summary_lines(report)[-1]
    assert to_json(report)["pooled"] is None


def test_monitor_cli_reports_coverage_and_fails_on_it(
    tmp_path: Path,
    calibrated: ModelRegistry,
    pipeline: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "monitoring"
    args = ["monitor", "--registry", str(calibrated.root), "--out", str(out)]
    assert main([*args, "--features", str(pipeline["features"])]) == 0
    assert "conformal coverage (cal@" in capsys.readouterr().out
    payload = json.loads((out / "monitoring.json").read_text())
    assert payload["conformal"]["pooled"]["rows"] > 0
    assert "## Conformal coverage" in (out / "report.md").read_text()

    # A predictor that promises 90% and almost never includes "dispute" must fail the job.
    broken_root = tmp_path / "broken"
    registry = _register(broken_root, pipeline)
    champion = registry.champion()
    good = calibrated.calibration("v0001")
    assert champion is not None
    assert good is not None
    useless = dataclasses.replace(good.predictor, q_dispute=1e-9)
    registry.add_calibration(champion.version, dataclasses.replace(good, predictor=useless))
    args = ["monitor", "--registry", str(broken_root), "--out", str(out), "--fail-on", "alert"]
    assert main([*args, "--features", str(pipeline["features"])]) == 1
    assert json.loads((out / "monitoring.json").read_text())["conformal"]["status"] == "alert"


def test_monitor_cli_registry_without_calibration_or_champion(
    tmp_path: Path, pipeline: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["monitor", "--features", str(pipeline["features"]), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        main([*args, "--registry", str(tmp_path / "empty")])
    assert "no champion" in capsys.readouterr().err
    _register(tmp_path / "reg", pipeline)
    assert main([*args, "--registry", str(tmp_path / "reg")]) == 0
    assert "has no calibration" in capsys.readouterr().out
    artifact = tmp_path / "reg" / "versions" / "v0001" / "model.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"x")
    with pytest.raises(SystemExit):
        main([*args, "--registry", str(tmp_path / "reg")])
    assert "manifest says" in capsys.readouterr().err


def test_raw_authorizations_carry_the_set_too(
    calibrated: ModelRegistry, pipeline: dict[str, Path]
) -> None:
    now = "2026-12-01T12:00:00+00:00"
    scorer = _scorer(calibrated, pipeline)
    with TestClient(create_app(scorer, online=OnlineFeatureStore())) as client:
        sign_up = {
            "type": "customer_created",
            "customer_id": "cus_new",
            "created_at": now,
            "country": "US",
            "email_domain_type": "freemail",
            "bin_country": "US",
        }
        assert client.post("/v1/events", json=sign_up).status_code == 200
        charge = {
            "transaction_id": "txn_new",
            "customer_id": "cus_new",
            "created_at": now,
            "kind": "one_off",
            "amount_cents": 1299,
            "network": "visa",
            "bin_country": "US",
        }
        body = client.post("/v1/score/authorization", json=charge).json()
    assert scorer.calibration is not None
    assert body["conformal"]["calibration_id"] == scorer.calibration.calibration_id
    ((labels, band),) = scorer.decide(np.array([body["probability"]]))
    assert (body["prediction_set"], body["band"]) == (labels, band)
