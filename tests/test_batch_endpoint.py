"""``POST /v1/score:batch``: the bulk, columnar twin of ``/v1/score``."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chargeback_prediction.cli import main
from chargeback_prediction.explain import load_model
from chargeback_prediction.features import FEATURE_NAMES, FEATURES, FeatureKind
from chargeback_prediction.modeling import FeatureMatrix, ModelKind
from chargeback_prediction.registry import MemoryShadowSink
from chargeback_prediction.service import Scorer, ShadowScorer, create_app
from chargeback_prediction.service.batch import BatchValidationError, feature_matrix
from chargeback_prediction.service.schemas import MAX_COLUMNAR_BATCH

URL = "/v1/score:batch"


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("batch")
    data, feats, models = root / "data", root / "features.csv", root / "models"
    assert main(["generate", "--customers", "1200", "--seed", "17", "--out", str(data)]) == 0
    assert main(["features", "--data", str(data), "--out", str(feats)]) == 0
    assert main(["train", "--features", str(feats), "--out", str(models)]) == 0
    return {"features": feats, "models": models}


@pytest.fixture(scope="module")
def matrix(pipeline: dict[str, Path]) -> FeatureMatrix:
    return FeatureMatrix.read_csv(pipeline["features"])


@pytest.fixture(scope="module")
def scorer(pipeline: dict[str, Path]) -> Scorer:
    return Scorer.from_artifacts(
        pipeline["models"], pipeline["features"], ModelKind.LOGREG, background_size=60
    )


@pytest.fixture(scope="module")
def client(scorer: Scorer) -> Iterator[TestClient]:
    with TestClient(create_app(scorer)) as c:
        yield c


def _body(matrix: FeatureMatrix, rows: range | list[int]) -> dict[str, Any]:
    return {
        "columns": list(FEATURE_NAMES),
        "transaction_ids": [matrix.transaction_ids[i] for i in rows],
        "rows": [matrix.X[i].tolist() for i in rows],
    }


def _single(matrix: FeatureMatrix, i: int) -> dict[str, Any]:
    features = {
        s.name: float(v) if s.kind is FeatureKind.NUMERIC else int(v)
        for s, v in zip(FEATURES, matrix.X[i], strict=True)
    }
    return {"transaction_id": matrix.transaction_ids[i], "features": features}


def test_scores_equal_the_row_wise_endpoint_and_the_model(
    client: TestClient, scorer: Scorer, matrix: FeatureMatrix
) -> None:
    rows = list(range(0, len(matrix), max(1, len(matrix) // 80)))
    bulk = client.post(URL, json=_body(matrix, rows))
    assert bulk.status_code == 200, bulk.text
    one_by_one = client.post("/v1/score", json={"transactions": [_single(matrix, i) for i in rows]})
    body, reference = bulk.json(), one_by_one.json()

    assert body["model_id"] == reference["model_id"] == scorer.model_id
    assert body["baseline_probability"] == reference["baseline_probability"]
    assert body["transaction_ids"] == [r["transaction_id"] for r in reference["results"]]
    np.testing.assert_allclose(
        body["probabilities"], [r["probability"] for r in reference["results"]], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        body["relative_risks"], [r["relative_risk"] for r in reference["results"]], rtol=1e-12
    )
    np.testing.assert_allclose(body["probabilities"], scorer.score(matrix.X[rows]), atol=1e-12)


def test_column_order_is_free(client: TestClient, matrix: FeatureMatrix) -> None:
    rows = [0, 5, 9]
    body = _body(matrix, rows)
    expected = client.post(URL, json=body).json()["probabilities"]
    shuffled = np.random.default_rng(0).permutation(len(FEATURE_NAMES))
    reordered = {
        "columns": [FEATURE_NAMES[j] for j in shuffled],
        "transaction_ids": body["transaction_ids"],
        "rows": [[row[j] for j in shuffled] for row in body["rows"]],
    }
    got = client.post(URL, json=reordered).json()["probabilities"]
    assert got == expected


def test_integers_in_rows_are_accepted(client: TestClient) -> None:
    body = {
        "columns": list(FEATURE_NAMES),
        "transaction_ids": ["t1"],
        "rows": [[0] * len(FEATURE_NAMES)],
    }
    assert client.post(URL, json=body).status_code == 200


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b["columns"].pop(), "missing columns: days_since_last_dispute"),
        (lambda b: b["columns"].__setitem__(0, "amount_eur"), "unknown columns: amount_eur"),
        (lambda b: b["columns"].__setitem__(0, b["columns"][1]), "repeated columns"),
    ],
)
def test_bad_columns_are_named(
    client: TestClient, matrix: FeatureMatrix, mutate: Any, message: str
) -> None:
    body = _body(matrix, [0])
    mutate(body)
    body["rows"] = [r[: len(body["columns"])] for r in body["rows"]]
    resp = client.post(URL, json=body)
    assert resp.status_code == 422
    assert message in resp.text


@pytest.mark.parametrize(
    ("feature", "value", "rule"),
    [
        ("email_disposable", 2, "must be 0 or 1"),
        ("email_disposable", 0.5, "must be 0 or 1"),
        ("attempts_24h", -1, "must be a non-negative integer"),
        ("attempts_24h", 1.5, "must be a non-negative integer"),
        ("account_age_days", -0.5, "must be non-negative"),
        ("amount_usd", 1e999, "must be a finite number"),  # JSON overflow parses to infinity
    ],
)
def test_out_of_range_values_name_the_row_and_feature(
    client: TestClient, matrix: FeatureMatrix, feature: str, value: float, rule: str
) -> None:
    body = _body(matrix, [0, 1, 2])
    body["rows"][1][FEATURE_NAMES.index(feature)] = value
    raw = client.post(URL, content=_dumps(body), headers={"Content-Type": "application/json"})
    assert raw.status_code == 422
    assert f"{matrix.transaction_ids[1]} (rows[1]): {feature}=" in raw.text
    assert rule in raw.text


def _dumps(body: dict[str, Any]) -> str:
    import json

    return json.dumps(body, allow_nan=True).replace("Infinity", "1e999")


def test_error_report_is_capped(client: TestClient, matrix: FeatureMatrix) -> None:
    body = _body(matrix, range(40))
    for row in body["rows"]:
        row[FEATURE_NAMES.index("email_disposable")] = 7
    detail = client.post(URL, json=body).json()["detail"]
    assert len(detail) == 11
    assert detail[-1] == "... and 30 more invalid values"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.update(rows=b["rows"][:-1]),
        lambda b: b["rows"][0].pop(),
        lambda b: b.update(transaction_ids=[b["transaction_ids"][0]] * len(b["rows"])),
        lambda b: b.update(columns=[], rows=[[] for _ in b["rows"]]),
        lambda b: b.update(extra=1),
        lambda b: b.update(rows=[], transaction_ids=[]),
        lambda b: b.update(transaction_ids=["" for _ in b["rows"]]),
    ],
)
def test_malformed_requests_are_rejected(
    client: TestClient, matrix: FeatureMatrix, mutate: Any
) -> None:
    body = _body(matrix, [0, 1, 2])
    mutate(body)
    assert client.post(URL, json=body).status_code == 422


def test_the_limit_is_documented_and_enforced(client: TestClient) -> None:
    n = MAX_COLUMNAR_BATCH + 1
    body: dict[str, Any] = {
        "columns": ["amount_usd"],
        "transaction_ids": [str(i) for i in range(n)],
        "rows": [[1.0]] * n,
    }
    assert client.post(URL, json=body).status_code == 422
    spec = client.get("/openapi.json").json()
    assert URL in spec["paths"]
    assert "BatchScoreRequest" in spec["components"]["schemas"]


def test_largest_batch_scores_every_row(client: TestClient, matrix: FeatureMatrix) -> None:
    n = 5_000  # larger than /v1/score's 1,000 limit
    idx = [i % len(matrix) for i in range(n)]
    body = _body(matrix, idx)
    body["transaction_ids"] = [f"t{i}" for i in range(n)]
    resp = client.post(URL, json=body)
    assert resp.status_code == 200
    assert len(resp.json()["probabilities"]) == n


def test_challenger_shadow_scores_bulk_traffic_too(
    pipeline: dict[str, Path], matrix: FeatureMatrix, scorer: Scorer
) -> None:
    gbm = load_model(pipeline["models"], ModelKind.GBM)
    shadow = ShadowScorer(model=gbm, kind=ModelKind.GBM, model_id="gbm@shadow")
    sink = MemoryShadowSink()
    rows = list(range(15))
    with TestClient(create_app(scorer, shadow=(shadow, sink))) as client:
        resp = client.post(URL, json=_body(matrix, rows))
        assert resp.status_code == 200
        assert client.get("/v1/model").json()["shadow"]["records_written"] == 15
    assert [r.transaction_id for r in sink.records] == [matrix.transaction_ids[i] for i in rows]
    assert [r.champion_probability for r in sink.records] == pytest.approx(
        resp.json()["probabilities"]
    )


# ------------------------------------------------------------ the validator itself


def test_feature_matrix_reorders_to_the_model_columns() -> None:
    names = ("amount_usd", "is_initial", "attempt")
    X = feature_matrix(["attempt", "amount_usd", "is_initial"], [[2, 9.5, 1]], ["t"], names)
    assert X.tolist() == [[9.5, 1.0, 2.0]]


def test_nan_is_rejected_as_non_finite() -> None:
    with pytest.raises(BatchValidationError, match="must be a finite number"):
        feature_matrix(["amount_usd"], [[float("nan")]], ["t"], ("amount_usd",))
