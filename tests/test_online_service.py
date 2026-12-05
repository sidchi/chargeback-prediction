"""``/v1/score/authorization`` and ``/v1/events``: raw authorizations scored from online state."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from chargeback_prediction.cli import main
from chargeback_prediction.features import FEATURE_NAMES, FeatureTable, build_features
from chargeback_prediction.features.online import OnlineFeatureStore
from chargeback_prediction.modeling import ModelKind
from chargeback_prediction.registry import MemoryShadowSink
from chargeback_prediction.service import Scorer, Settings, ShadowScorer, create_app
from chargeback_prediction.synthetic import SyntheticDataset, read_dataset
from chargeback_prediction.synthetic.schema import Transaction

NOW = datetime(2030, 1, 1, tzinfo=UTC)
"""Well after the synthetic data ends, so new events are never "late"."""


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("online_service")
    data, feats, models = root / "data", root / "features.csv", root / "models"
    assert main(["generate", "--customers", "1000", "--seed", "3", "--out", str(data)]) == 0
    assert main(["features", "--data", str(data), "--out", str(feats)]) == 0
    assert main(["train", "--features", str(feats), "--out", str(models)]) == 0
    return {"data": data, "features": feats, "models": models}


@pytest.fixture(scope="module")
def dataset(pipeline: dict[str, Path]) -> SyntheticDataset:
    return read_dataset(pipeline["data"])


@pytest.fixture(scope="module")
def table(dataset: SyntheticDataset) -> FeatureTable:
    return build_features(dataset)


@pytest.fixture(scope="module")
def scorer(pipeline: dict[str, Path]) -> Scorer:
    return Scorer.from_artifacts(
        pipeline["models"], pipeline["features"], ModelKind.LOGREG, background_size=80
    )


@pytest.fixture
def client(scorer: Scorer, dataset: SyntheticDataset) -> Iterator[TestClient]:
    with TestClient(create_app(scorer, online=OnlineFeatureStore.from_dataset(dataset))) as c:
        yield c


def _auth_json(txn: Transaction, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "transaction_id": txn.transaction_id,
        "customer_id": txn.customer_id,
        "subscription_id": txn.subscription_id,
        "created_at": txn.created_at.isoformat(),
        "kind": txn.kind.value,
        "amount_cents": txn.amount_cents,
        "currency": txn.currency,
        "network": txn.network.value,
        "bin_country": txn.bin_country,
        "ip_country": txn.ip_country,
        "attempt": txn.attempt,
    }
    body.update(overrides)
    return body


def _new_auth(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "transaction_id": "txn_new",
        "customer_id": "cus_new",
        "created_at": NOW.isoformat(),
        "kind": "one_off",
        "amount_cents": 4_999,
        "network": "visa",
        "bin_country": "US",
        "ip_country": "US",
    }
    body.update(overrides)
    return body


def _sign_up(client: TestClient, customer_id: str = "cus_new", at: datetime = NOW) -> None:
    resp = client.post(
        "/v1/events",
        json={
            "type": "customer_created",
            "customer_id": customer_id,
            "created_at": at.isoformat(),
            "country": "US",
            "email_domain_type": "disposable",
            "bin_country": "US",
        },
    )
    assert resp.status_code == 200, resp.text


# ------------------------------------------------------------------ end to end


def test_raw_authorization_scores_exactly_like_its_batch_feature_row(
    scorer: Scorer, dataset: SyntheticDataset, table: FeatureTable
) -> None:
    """The acceptance test for training/serving skew: for historical charges of every kind,
    replaying events up to the charge and posting the raw authorization gives the batch
    feature row and the same probability ``/v1/score`` gives for that row."""
    rows = {r.transaction_id: r for r in table}
    approved = [t for t in dataset.transactions if t.transaction_id in rows]
    by_kind = {t.kind: t for t in approved[len(approved) // 2 :]}  # one per kind, mid-history
    retry = next(t for t in reversed(approved) if t.attempt > 1)
    picks = [*by_kind.values(), retry]
    assert len(picks) == 4

    for txn in picks:
        store = OnlineFeatureStore.from_dataset(dataset, until=txn.created_at)
        with TestClient(create_app(scorer, online=store)) as client:
            resp = client.post("/v1/score/authorization", json=_auth_json(txn))
            assert resp.status_code == 200, resp.text
            out = resp.json()
            batch = rows[txn.transaction_id].values
            online = [out["features"][name] for name in FEATURE_NAMES]
            np.testing.assert_allclose(online, batch, rtol=1e-9)

            payload = dict(zip(FEATURE_NAMES, online, strict=True))
            offline = client.post(
                "/v1/score",
                json={"transactions": [{"transaction_id": "x", "features": payload}]},
            ).json()["results"][0]
            assert out["probability"] == pytest.approx(offline["probability"], rel=1e-12)
            assert out["relative_risk"] == pytest.approx(offline["relative_risk"], rel=1e-12)
            assert out["model_id"] == scorer.model_id


def test_events_drive_the_next_score(client: TestClient) -> None:
    _sign_up(client)
    start = NOW + timedelta(minutes=5)
    sub = {"subscription_id": "sub_new"}
    assert (
        client.post(
            "/v1/events",
            json={
                "type": "subscription_started",
                "customer_id": "cus_new",
                "plan": "monthly",
                "started_at": start.isoformat(),
                **sub,
            },
        ).status_code
        == 200
    )

    initial = _new_auth(kind="initial", created_at=start.isoformat(), **sub)
    first = client.post("/v1/score/authorization", json=initial).json()["features"]
    assert first["is_initial"] == 1
    assert first["email_disposable"] == 1
    assert first["account_age_days"] == pytest.approx(5 / 1440)
    assert first["attempts_24h"] == 0

    for approved, minutes in ((False, 5), (True, 6)):
        attempt = {**initial, "created_at": (NOW + timedelta(minutes=minutes)).isoformat()}
        resp = client.post(
            "/v1/events", json={"type": "attempt", "authorization": attempt, "approved": approved}
        )
        assert resp.status_code == 200
    events = [
        {
            "type": "card_updated",
            "customer_id": "cus_new",
            "source": "account_updater",
            "at": (NOW + timedelta(days=20)).isoformat(),
        },
        {
            "type": "dispute_filed",
            "customer_id": "cus_new",
            "reason_code": "visa:10.4",
            "filed_at": (NOW + timedelta(days=25)).isoformat(),
        },
        {
            "type": "cancel_requested",
            "subscription_id": "sub_new",
            "at": (NOW + timedelta(days=28)).isoformat(),
        },
    ]
    for event in events:
        resp = client.post("/v1/events", json=event)
        assert resp.status_code == 200, resp.text
        assert resp.json()["type"] == event["type"]

    renewal_at = start + timedelta(days=30)
    renewal = _new_auth(
        transaction_id="txn_renewal",
        kind="renewal",
        created_at=renewal_at.isoformat(),
        ip_country=None,
        **sub,
    )
    f = client.post("/v1/score/authorization", json=renewal).json()["features"]
    assert (f["attempts_7d"], f["declines_30d"]) == (0, 1)
    assert f["prior_approved_renewals"] == 0  # the initial charge is not a renewal
    assert f["prior_subscription_declines"] == 1
    assert (f["au_updates_90d"], f["prior_disputes"], f["prior_fraud_disputes"]) == (1, 1, 1)
    assert f["charged_after_cancel_request"] == 1
    assert f["ip_missing"] == 1

    info = client.get("/v1/model").json()["online"]
    assert info["latest_event_at"].startswith((NOW + timedelta(days=28)).date().isoformat())
    assert info["events_applied"] > 0


def test_scoring_does_not_record_the_authorization(client: TestClient) -> None:
    _sign_up(client)
    for _ in range(3):
        resp = client.post("/v1/score/authorization", json=_new_auth())
        assert resp.json()["features"]["attempts_1h"] == 0


def test_authorization_scores_are_shadowed(scorer: Scorer, dataset: SyntheticDataset) -> None:
    sink = MemoryShadowSink()
    shadow = ShadowScorer(model=scorer.model, kind=scorer.kind, model_id="logreg@shadow")
    store = OnlineFeatureStore.from_dataset(dataset)
    with TestClient(create_app(scorer, shadow=(shadow, sink), online=store)) as client:
        _sign_up(client)
        out = client.post("/v1/score/authorization", json=_new_auth()).json()
    (record,) = sink.records
    assert record.transaction_id == "txn_new"
    assert record.challenger_probability == pytest.approx(out["probability"])


# ---------------------------------------------------------------------- errors


def test_unknown_late_and_duplicate_entities(client: TestClient, dataset: SyntheticDataset) -> None:
    resp = client.post("/v1/score/authorization", json=_new_auth(customer_id="cus_ghost"))
    assert resp.status_code == 404
    assert "unknown customer 'cus_ghost'" in resp.json()["detail"]

    old = dataset.transactions[0]
    resp = client.post("/v1/score/authorization", json=_auth_json(old))
    assert resp.status_code == 409
    assert "older than customer" in resp.json()["detail"]

    _sign_up(client)
    dup = client.post(
        "/v1/events",
        json={
            "type": "customer_created",
            "customer_id": "cus_new",
            "created_at": NOW.isoformat(),
            "country": "US",
            "email_domain_type": "corporate",
            "bin_country": "US",
        },
    )
    assert dup.status_code == 409
    late = client.post(
        "/v1/events",
        json={
            "type": "card_updated",
            "customer_id": "cus_new",
            "source": "customer",
            "at": (NOW - timedelta(days=1)).isoformat(),
        },
    )
    assert late.status_code == 409
    missing_sub = client.post(
        "/v1/events",
        json={"type": "cancel_requested", "subscription_id": "sub_ghost", "at": NOW.isoformat()},
    )
    assert missing_sub.status_code == 404


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (_new_auth(kind="renewal"), "subscription_id is required"),
        (_new_auth(created_at="2030-01-01T00:00:00"), "timezone"),
        (_new_auth(bin_country="usa"), "pattern"),
        (_new_auth(amount_cents=-5), "greater than or equal"),
        (_new_auth(features={}), "Extra inputs"),
    ],
)
def test_authorization_validation(client: TestClient, body: dict[str, Any], fragment: str) -> None:
    resp = client.post("/v1/score/authorization", json=body)
    assert resp.status_code == 422
    assert fragment in resp.text


def test_event_validation(client: TestClient) -> None:
    unknown_type = client.post("/v1/events", json={"type": "refund", "customer_id": "c"})
    assert unknown_type.status_code == 422
    bad_code = client.post(
        "/v1/events",
        json={
            "type": "dispute_filed",
            "customer_id": "c",
            "reason_code": "visa:99.9",
            "filed_at": NOW.isoformat(),
        },
    )
    assert bad_code.status_code == 422
    assert "99.9" in bad_code.text


def test_online_endpoints_need_an_event_source(scorer: Scorer) -> None:
    with TestClient(create_app(scorer)) as client:
        assert client.get("/v1/model").json()["online"] is None
        for path, body in (
            ("/v1/score/authorization", _new_auth()),
            (
                "/v1/events",
                {"type": "cancel_requested", "subscription_id": "s", "at": NOW.isoformat()},
            ),
        ):
            resp = client.post(path, json=body)
            assert resp.status_code == 503
            assert "CBP_EVENTS" in resp.json()["detail"]


def test_openapi_documents_online_endpoints(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert {"/v1/score/authorization", "/v1/events"} <= set(spec["paths"])
    event_schema = spec["paths"]["/v1/events"]["post"]["requestBody"]["content"]
    assert "discriminator" in str(event_schema) or "oneOf" in str(spec["components"])


# -------------------------------------------------------------- settings and CLI


def test_settings_load_the_online_store(pipeline: dict[str, Path]) -> None:
    assert Settings.from_env({}).events is None
    settings = Settings.from_env(
        {
            "CBP_EVENTS": str(pipeline["data"]),
            "CBP_MODELS_DIR": str(pipeline["models"]),
            "CBP_FEATURES": str(pipeline["features"]),
            "CBP_BACKGROUND_SIZE": "40",
        }
    )
    assert settings.events == pipeline["data"]
    assert Settings().load_online_store() is None
    with TestClient(create_app(settings=settings)) as client:
        info = client.get("/v1/model").json()["online"]
    assert info["customers"] == 1000


def test_cli_serve_with_events(
    pipeline: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    apps: list[Any] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setenv("CBP_MODELS_DIR", str(pipeline["models"]))
    monkeypatch.setenv("CBP_FEATURES", str(pipeline["features"]))
    assert main(["serve", "--events", str(pipeline["data"])]) == 0
    assert "online features: 1000 customers" in capsys.readouterr().out
    with TestClient(apps[0]) as client:
        assert client.get("/v1/model").json()["online"]["customers"] == 1000

    with pytest.raises(SystemExit) as exc:
        main(["serve", "--events", str(pipeline["data"] / "missing")])
    assert exc.value.code == 2


def test_example_payloads_are_valid(client: TestClient) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    event = json.loads((examples / "customer_created_event.json").read_text())
    auth = json.loads((examples / "authorization_request.json").read_text())
    assert client.post("/v1/events", json=event).status_code == 200
    resp = client.post("/v1/score/authorization", json=auth)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert out["features"]["email_disposable"] == 1
    assert out["features"]["billing_bin_mismatch"] == 1
    assert 0 < out["probability"] < 1
