from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from chargeback_prediction.cli import main
from chargeback_prediction.explain import load_model
from chargeback_prediction.features import FEATURES, FeatureKind, FeatureSpec
from chargeback_prediction.modeling import Classifier, FeatureMatrix, ModelKind, predict_risk
from chargeback_prediction.registry import (
    FeatureSpecMismatchError,
    GateConfig,
    GateDecision,
    IntegrityError,
    JsonlShadowSink,
    MemoryShadowSink,
    ModelRegistry,
    ModelVersion,
    RegistryError,
    ShadowRecord,
    evaluate_promotion,
    feature_fingerprint,
    gate_window,
    read_shadow_log,
    summarize_shadow,
)
from chargeback_prediction.registry.shadow import _ranks
from chargeback_prediction.service import Scorer, Settings, ShadowScorer, create_app

T0 = datetime(2026, 12, 1, tzinfo=UTC)
FAST_GATE = GateConfig(n_resamples=200)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("registry")
    data, feats, models = root / "data", root / "features.csv", root / "models"
    assert main(["generate", "--customers", "2500", "--seed", "5", "--out", str(data)]) == 0
    assert main(["features", "--data", str(data), "--out", str(feats)]) == 0
    assert main(["train", "--features", str(feats), "--out", str(models)]) == 0
    # A model with no signal at all: the constant training base rate for every charge.
    matrix = FeatureMatrix.read_csv(feats)
    prior = DummyClassifier(strategy="prior").fit(matrix.X, matrix.y)
    joblib.dump(prior, models / "prior.joblib")
    return {"features": feats, "models": models, "prior": models / "prior.joblib"}


@pytest.fixture(scope="module")
def matrix(pipeline: dict[str, Path]) -> FeatureMatrix:
    return FeatureMatrix.read_csv(pipeline["features"])


def _register_prior(registry: ModelRegistry, pipeline: dict[str, Path]) -> ModelVersion:
    """The no-signal model, registered with the real models' training window."""
    real, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG, now=T0)
    mv, _ = registry.register(pipeline["prior"], kind=ModelKind.LOGREG, window=real.window, now=T0)
    return mv


# ----------------------------------------------------------------- fingerprint


def test_fingerprint_is_stable_and_tracks_the_input_contract() -> None:
    base = feature_fingerprint()
    assert base == feature_fingerprint(FEATURES)
    assert len(base) == 16

    reordered = (FEATURES[1], FEATURES[0], *FEATURES[2:])
    assert feature_fingerprint(reordered) != base
    assert feature_fingerprint(FEATURES[:-1]) != base
    retyped = (dataclasses.replace(FEATURES[0], kind=FeatureKind.COUNT), *FEATURES[1:])
    assert feature_fingerprint(retyped) != base
    assert feature_fingerprint(spec_version=999) != base


def test_fingerprint_ignores_documentation() -> None:
    reworded: tuple[FeatureSpec, ...] = tuple(
        dataclasses.replace(f, description="edited") for f in FEATURES
    )
    assert feature_fingerprint(reworded) == feature_fingerprint()


# ----------------------------------------------------------------- store


def test_register_copies_artifact_and_records_training_window(
    tmp_path: Path, pipeline: dict[str, Path]
) -> None:
    registry = ModelRegistry(tmp_path / "reg")
    assert registry.versions() == []
    assert registry.champion() is None

    mv, created = registry.register_training_output(pipeline["models"], ModelKind.GBM, now=T0)
    assert created
    assert mv.version == "v0001"
    assert mv.kind is ModelKind.GBM
    assert mv.model_id.startswith("gbm@")
    assert len(mv.model_id) == len("gbm@") + 12
    assert mv.feature_fingerprint == feature_fingerprint()
    assert mv.registered_at == T0
    metrics = json.loads((pipeline["models"] / "metrics.json").read_text())
    assert mv.window.cutoff.isoformat() == metrics["split"]["cutoff"]
    assert mv.window.test_fraction == metrics["split"]["test_fraction"]
    assert mv.metrics["pr_auc"] == pytest.approx(metrics["models"]["gbm"]["pr_auc"])
    assert registry.get("v0001") == mv
    # Same id as the artifact-directory path, so audit trails survive the switch.
    from chargeback_prediction.service import artifact_id

    assert mv.model_id == artifact_id(ModelKind.GBM, pipeline["models"] / "model_gbm.joblib")
    # No half-written staging directories left behind.
    assert sorted(p.name for p in registry.root.iterdir()) == ["events.jsonl", "versions"]


def test_register_is_idempotent_on_content(tmp_path: Path, pipeline: dict[str, Path]) -> None:
    registry = ModelRegistry(tmp_path)
    first, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    again, created = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    assert not created
    assert again == first
    second, created = registry.register_training_output(pipeline["models"], ModelKind.GBM)
    assert created
    assert second.version == "v0002"
    assert [v.version for v in registry.versions()] == ["v0001", "v0002"]
    assert [e["event"] for e in registry.events()] == ["register", "register"]


def test_register_rejects_metrics_without_test_fraction(
    tmp_path: Path, pipeline: dict[str, Path]
) -> None:
    models = tmp_path / "old"
    models.mkdir()
    (models / "model_logreg.joblib").write_bytes(
        (pipeline["models"] / "model_logreg.joblib").read_bytes()
    )
    metrics = json.loads((pipeline["models"] / "metrics.json").read_text())
    del metrics["split"]["test_fraction"]
    (models / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="re-run `cbp train`"):
        ModelRegistry(tmp_path / "reg").register_training_output(models, ModelKind.LOGREG)
    with pytest.raises(FileNotFoundError):
        ModelRegistry(tmp_path / "reg").register_training_output(models, ModelKind.GBM)


def test_load_verifies_hash_and_feature_spec(tmp_path: Path, pipeline: dict[str, Path]) -> None:
    registry = ModelRegistry(tmp_path)
    mv, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    model = registry.load(mv.version)
    offline = load_model(pipeline["models"], ModelKind.LOGREG)
    x = np.zeros((1, len(FEATURES)))
    assert predict_risk(model, x) == pytest.approx(predict_risk(offline, x))

    with pytest.raises(FeatureSpecMismatchError, match="retrain"):
        registry.load(mv.version, expected_fingerprint="0" * 16)

    artifact = tmp_path / "versions" / mv.version / "model.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    with pytest.raises(IntegrityError, match="manifest says"):
        registry.load(mv.version)


def test_unknown_versions_are_errors(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    for name in ("v0009", "../etc", "latest"):
        with pytest.raises(RegistryError, match="no model version"):
            registry.get(name)
    with pytest.raises(RegistryError):
        registry.promote("v0001")
    with pytest.raises(RegistryError, match="no earlier champion"):
        registry.rollback()


def test_promote_and_rollback_move_aliases_with_an_audit_trail(
    tmp_path: Path, pipeline: dict[str, Path]
) -> None:
    registry = ModelRegistry(tmp_path)
    v1, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    v2, _ = registry.register_training_output(pipeline["models"], ModelKind.GBM)
    v3 = _register_prior(registry, pipeline)

    assert registry.promote(v1.version, now=T0) is None
    registry.set_challenger(v2.version)
    assert registry.aliases() == {"champion": "v0001", "challenger": "v0002"}
    with pytest.raises(RegistryError, match="already the champion"):
        registry.set_challenger(v1.version)
    with pytest.raises(RegistryError, match="already the champion"):
        registry.promote(v1.version)

    replaced = registry.promote(v2.version, gate={"decision": "promote"})
    assert replaced == v1
    assert registry.aliases() == {"champion": "v0002"}  # challenger cleared on promotion
    registry.promote(v3.version, forced=True)
    assert registry.champion() == v3

    assert registry.rollback() == v2
    assert registry.rollback() == v1
    with pytest.raises(RegistryError):
        registry.rollback()

    events = list(registry.events())
    promotes = [e for e in events if e["event"] == "promote"]
    assert [p["previous"] for p in promotes] == [None, "v0001", "v0002"]
    assert promotes[1]["gate"] == {"decision": "promote"}
    assert [p["forced"] for p in promotes] == [False, False, True]
    assert [e["version"] for e in events if e["event"] == "rollback"] == ["v0002", "v0001"]
    registry.set_challenger(None)
    assert "challenger" not in registry.aliases()


# ----------------------------------------------------------------- gate


def test_gate_window_is_post_cutoff_mature_traffic(
    tmp_path: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    registry = ModelRegistry(tmp_path)
    mv, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    window = gate_window(matrix, mv)
    assert len(window) > 0
    assert min(window.created_at) >= mv.window.cutoff
    assert window.mature.all()
    later = dataclasses.replace(
        mv, window=dataclasses.replace(mv.window, cutoff=window.created_at[len(window) // 2])
    )
    assert len(gate_window(matrix, mv, later)) < len(window)


def test_gate_promotes_a_model_that_saves_money(
    tmp_path: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    registry = ModelRegistry(tmp_path)
    real, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    prior = _register_prior(registry, pipeline)
    champion = (prior, registry.load(prior.version))
    challenger = (real, registry.load(real.version))

    result = evaluate_promotion(champion, challenger, matrix, FAST_GATE)
    assert result.decision is GateDecision.PROMOTE, result.render()
    assert result.passed
    assert result.savings_per_1k is not None
    assert result.savings_per_1k.low > 0
    assert result.pr_auc_difference is not None
    assert result.pr_auc_difference.estimate > 0
    # A constant 2% never clears the expected-cost break-even, so it blocks nothing.
    assert result.champion.block_rate == 0
    assert result.challenger.cost_per_1k < result.champion.cost_per_1k
    assert result.savings_per_1k.estimate == pytest.approx(
        result.champion.cost_per_1k - result.challenger.cost_per_1k
    )
    data = result.to_dict()
    assert data["decision"] == "promote"
    assert json.loads(json.dumps(data)) == data
    assert "PROMOTE" in result.render()

    # The same evidence, read the other way round, keeps the incumbent.
    reverse = evaluate_promotion(challenger, champion, matrix, FAST_GATE)
    assert reverse.decision is GateDecision.REJECT
    assert "keeping the champion" in reverse.reason


def test_gate_respects_the_savings_margin(
    tmp_path: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    registry = ModelRegistry(tmp_path)
    real, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    prior = _register_prior(registry, pipeline)
    pair = ((prior, registry.load(prior.version)), (real, registry.load(real.version)))
    strict = dataclasses.replace(FAST_GATE, min_savings_per_1k=1e9)
    assert evaluate_promotion(*pair, matrix, strict).decision is GateDecision.REJECT


def test_gate_refuses_to_decide_on_too_few_disputes(
    tmp_path: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    registry = ModelRegistry(tmp_path)
    real, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    prior = _register_prior(registry, pipeline)
    pair = ((prior, registry.load(prior.version)), (real, registry.load(real.version)))
    result = evaluate_promotion(*pair, matrix, dataclasses.replace(FAST_GATE, min_disputes=10**6))
    assert result.decision is GateDecision.INSUFFICIENT_DATA
    assert result.savings_per_1k is None

    # Nothing after the cutoff at all: still a clean "insufficient", not a crash.
    future = dataclasses.replace(
        real, window=dataclasses.replace(real.window, cutoff=datetime(2100, 1, 1, tzinfo=UTC))
    )
    empty = evaluate_promotion(pair[0], (future, pair[1][1]), matrix, FAST_GATE)
    assert empty.decision is GateDecision.INSUFFICIENT_DATA
    assert empty.rows == 0
    assert empty.window_start is None
    assert "insufficient_data" in json.dumps(empty.to_dict())


def test_gate_rejects_the_same_artifact(
    tmp_path: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    registry = ModelRegistry(tmp_path)
    mv, _ = registry.register_training_output(pipeline["models"], ModelKind.LOGREG)
    model = registry.load(mv.version)
    result = evaluate_promotion((mv, model), (mv, model), matrix, FAST_GATE)
    assert result.decision is GateDecision.REJECT
    assert "same artifact" in result.reason


@pytest.mark.parametrize("kwargs", [{"level": 1.0}, {"n_resamples": 0}, {"min_disputes": 0}])
def test_gate_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        GateConfig(**kwargs)


# ----------------------------------------------------------------- shadow records


def _record(i: int, champ: float, chall: float, amount: float = 50.0) -> ShadowRecord:
    return ShadowRecord(
        scored_at=T0.isoformat(),
        transaction_id=f"txn_{i}",
        amount_usd=amount,
        champion_id="logreg@a",
        champion_probability=champ,
        challenger_id="gbm@b",
        challenger_probability=chall,
    )


def test_jsonl_sink_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "shadow.jsonl"
    sink = JsonlShadowSink(path)
    records = [_record(i, 0.01 * i, 0.02 * i) for i in range(5)]
    sink.write(records[:2])
    sink.write([])
    sink.write(records[2:])
    assert read_shadow_log(path) == records

    path.write_text(path.read_text() + "\n{not json}\n")
    with pytest.raises(ValueError, match=r"shadow\.jsonl:7"):
        read_shadow_log(path)


def test_summary_of_identical_models_is_quiet() -> None:
    records = [_record(i, p, p) for i, p in enumerate(np.linspace(0.001, 0.9, 50))]
    (summary,) = summarize_shadow(records)
    assert summary.rows == 50
    assert summary.mean_abs_difference == 0
    assert summary.rank_correlation == pytest.approx(1.0)
    assert summary.disagreement_rate == 0
    assert summary.champion_block_rate == summary.challenger_block_rate > 0
    assert "decisions that flip  0.00%" in summary.render()


def test_summary_counts_flipped_decisions_per_model_pair() -> None:
    # Champion blocks nothing; challenger is certain about the first ten.
    records = [_record(i, 0.001, 0.99 if i < 10 else 0.001) for i in range(40)]
    records.append(dataclasses.replace(_record(99, 0.5, 0.5), challenger_id="gbm@c"))
    first, second = summarize_shadow(records)
    assert (first.challenger_id, first.rows) == ("gbm@b", 40)
    assert first.disagreement_rate == pytest.approx(10 / 40)
    assert first.challenger_block_rate == pytest.approx(10 / 40)
    assert first.champion_block_rate == 0
    assert second.rows == 1
    assert np.isnan(second.rank_correlation)


def test_ranks_average_ties() -> None:
    np.testing.assert_array_equal(_ranks(np.array([0.3, 0.1, 0.3, 0.2])), [2.5, 0, 2.5, 1])


# ----------------------------------------------------------------- service


class _Broken:
    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.bool_]) -> Self:
        return self

    def predict_proba(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        raise RuntimeError("challenger exploded")


def _payload(matrix: FeatureMatrix, rows: range) -> dict[str, Any]:
    def features(i: int) -> dict[str, float]:
        return {
            spec.name: float(v) if spec.kind is FeatureKind.NUMERIC else int(v)
            for spec, v in zip(FEATURES, matrix.X[i], strict=True)
        }

    return {
        "transactions": [
            {"transaction_id": matrix.transaction_ids[i], "features": features(i)} for i in rows
        ]
    }


@pytest.fixture(scope="module")
def champion(pipeline: dict[str, Path]) -> Scorer:
    return Scorer.from_artifacts(
        pipeline["models"], pipeline["features"], ModelKind.LOGREG, background_size=50
    )


def test_shadow_scores_are_logged_not_returned(
    pipeline: dict[str, Path], matrix: FeatureMatrix, champion: Scorer
) -> None:
    gbm: Classifier = load_model(pipeline["models"], ModelKind.GBM)
    shadow = ShadowScorer(model=gbm, kind=ModelKind.GBM, model_id="gbm@shadow")
    sink = MemoryShadowSink()
    rows = range(0, 20)
    with TestClient(create_app(champion)) as plain:
        expected = plain.post("/v1/score", json=_payload(matrix, rows)).json()
        assert plain.get("/v1/model").json()["shadow"] is None
    with TestClient(create_app(champion, shadow=(shadow, sink))) as client:
        resp = client.post("/v1/score", json=_payload(matrix, rows))
        assert resp.status_code == 200
        assert resp.json() == expected  # the caller sees only the champion
        info = client.get("/v1/model").json()

    assert info["shadow"] == {
        "model_id": "gbm@shadow",
        "kind": "gbm",
        "registry_version": None,
        "records_written": 20,
        "failures": 0,
    }
    assert [r.transaction_id for r in sink.records] == [matrix.transaction_ids[i] for i in rows]
    returned = [r["probability"] for r in expected["results"]]
    assert [r.champion_probability for r in sink.records] == pytest.approx(returned)
    assert [r.challenger_probability for r in sink.records] == pytest.approx(
        predict_risk(gbm, matrix.X[list(rows)]).tolist()
    )
    assert {r.champion_id for r in sink.records} == {champion.model_id}
    assert [r.amount_usd for r in sink.records] == pytest.approx(matrix.X[list(rows), 0].tolist())


def test_broken_challenger_never_fails_a_request(
    matrix: FeatureMatrix, champion: Scorer, caplog: pytest.LogCaptureFixture
) -> None:
    shadow = ShadowScorer(model=_Broken(), kind=ModelKind.GBM, model_id="gbm@broken")
    sink = MemoryShadowSink()
    with TestClient(create_app(champion, shadow=(shadow, sink))) as client:
        assert client.post("/v1/score", json=_payload(matrix, range(3))).status_code == 200
        assert client.post("/v1/score", json=_payload(matrix, range(3))).status_code == 200
        info = client.get("/v1/model").json()["shadow"]
    assert info["failures"] == 2
    assert info["records_written"] == 0
    assert sink.records == []
    assert "shadow scoring failed for challenger gbm@broken" in caplog.text


@pytest.fixture
def registry_dir(tmp_path: Path, pipeline: dict[str, Path]) -> Path:
    root = tmp_path / "registry"
    assert main(["registry", "register", "--registry", str(root), "--models",
                 str(pipeline["models"]), "--model", "logreg"]) == 0  # fmt: skip
    assert main(["registry", "register", "--registry", str(root), "--models",
                 str(pipeline["models"]), "--model", "gbm"]) == 0  # fmt: skip
    return root


def test_settings_load_champion_and_challenger_from_registry(
    registry_dir: Path, pipeline: dict[str, Path], matrix: FeatureMatrix
) -> None:
    env = {"CBP_REGISTRY": str(registry_dir), "CBP_FEATURES": str(pipeline["features"]),
           "CBP_SHADOW_LOG": str(registry_dir / "s.jsonl")}  # fmt: skip
    settings = dataclasses.replace(Settings.from_env(env), background_size=50)
    assert settings.registry == registry_dir
    registry = ModelRegistry(registry_dir)
    champ, chall = registry.champion(), registry.challenger()
    assert champ is not None
    assert chall is not None

    with TestClient(create_app(settings=settings)) as client:
        info = client.get("/v1/model").json()
        assert info["model_id"] == champ.model_id
        assert info["kind"] == "logreg"
        assert info["registry_version"] == "v0001"
        assert info["shadow"]["model_id"] == chall.model_id
        assert info["shadow"]["registry_version"] == "v0002"
        assert client.post("/v1/score", json=_payload(matrix, range(5))).status_code == 200
    assert len(read_shadow_log(registry_dir / "s.jsonl")) == 5


def test_settings_without_challenger_or_champion(tmp_path: Path, registry_dir: Path) -> None:
    ModelRegistry(registry_dir).set_challenger(None)
    assert Settings(registry=registry_dir).load_shadow() is None
    assert Settings().load_shadow() is None
    with pytest.raises(RegistryError, match="no champion"):
        Settings(registry=tmp_path / "empty").load_scorer()


# ----------------------------------------------------------------- CLI


def test_cli_register_list_promote_rollback(
    registry_dir: Path, pipeline: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    reg = ["--registry", str(registry_dir)]
    # The fixture registered logreg (first, so champion) and then gbm (so challenger).
    assert ModelRegistry(registry_dir).aliases() == {"champion": "v0001", "challenger": "v0002"}
    assert main(["registry", "register", *reg, "--models", str(pipeline["models"]),
                 "--model", "logreg"]) == 0  # fmt: skip
    assert "v0001 is already the champion" in capsys.readouterr().out

    assert main(["registry", "register", *reg, "--models", str(pipeline["models"]),
                 "--model", "gbm"]) == 0  # fmt: skip
    assert "already registered as v0002" in capsys.readouterr().out
    assert sum(e["event"] == "challenger" for e in ModelRegistry(registry_dir).events()) == 1

    assert main(["registry", "list", *reg]) == 0
    listing = capsys.readouterr().out
    assert "champion" in listing
    assert "challenger" in listing
    assert feature_fingerprint() in listing

    gate = ["--features", str(pipeline["features"]), "--resamples", "100", "--level", "0.9"]
    code = main(["registry", "promote", *reg, *gate, "--dry-run", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert code == (0 if result["decision"] == "promote" else 1)
    assert result["champion"]["version"] == "v0001"
    assert ModelRegistry(registry_dir).aliases()["champion"] == "v0001"  # dry run

    # An impossible margin always rejects; --force overrides and says so.
    assert main(["registry", "promote", *reg, *gate, "--min-savings", "1e9"]) == 1
    assert "REJECT" in capsys.readouterr().out
    assert main(["registry", "promote", *reg, *gate, "--min-savings", "1e9", "--force"]) == 0
    assert "forced past the gate" in capsys.readouterr().out
    registry = ModelRegistry(registry_dir)
    assert registry.aliases() == {"champion": "v0002"}
    last = list(registry.events())[-1]
    assert last["forced"] is True
    assert last["gate"]["decision"] == "reject"

    assert main(["registry", "rollback", *reg]) == 0
    assert "champion is now v0001" in capsys.readouterr().out


def test_cli_promote_errors(
    registry_dir: Path,
    tmp_path: Path,
    pipeline: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    reg = ["--registry", str(registry_dir)]
    with pytest.raises(SystemExit) as exc:
        main(["registry", "promote", *reg, "--version", "v0001"])
    assert exc.value.code == 2
    assert "already the champion" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["registry", "promote", *reg, "--features", str(tmp_path / "missing.csv")])
    assert "not found" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["registry", "promote", "--registry", str(tmp_path / "empty")])
    assert "no challenger set" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["registry", "rollback", "--registry", str(tmp_path / "empty")])
    with pytest.raises(SystemExit):
        main(["registry", "register", "--registry", str(tmp_path / "r"), "--models",
              str(tmp_path)])  # fmt: skip
    assert "not found" in capsys.readouterr().err


def test_cli_list_empty_and_shadow_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reg = ["--registry", str(tmp_path)]
    assert main(["registry", "list", *reg]) == 0
    assert "is empty" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["registry", "shadow-report", *reg])
    assert "shadow.jsonl not found" in capsys.readouterr().err

    (tmp_path / "shadow.jsonl").write_text("")
    assert main(["registry", "shadow-report", *reg]) == 0
    assert "no shadow records yet" in capsys.readouterr().out

    JsonlShadowSink(tmp_path / "shadow.jsonl").write([_record(i, 0.01, 0.02) for i in range(4)])
    assert main(["registry", "shadow-report", *reg]) == 0
    assert "logreg@a (champion) vs gbm@b (challenger)" in capsys.readouterr().out


def test_cli_serve_refuses_a_registry_without_champion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CBP_REGISTRY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--registry", str(tmp_path)])
    assert exc.value.code == 2
    assert "no champion" in capsys.readouterr().err


@pytest.fixture(autouse=True)
def _no_registry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CBP_REGISTRY", raising=False)
