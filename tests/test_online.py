"""Online feature store: window semantics, ordering contract, and parity with the batch pipeline."""

from __future__ import annotations

import dataclasses
import threading
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.features import FEATURE_NAMES, HISTORY_CAP_DAYS, build_features
from chargeback_prediction.features import online as online_mod
from chargeback_prediction.features.online import (
    AttemptRecorded,
    Authorization,
    CustomerCreated,
    CustomerRecord,
    DuplicateEntityError,
    OnlineFeatureStore,
    OutOfOrderEventError,
    ParityReport,
    SubscriptionStarted,
    UnknownEntityError,
    _Window,
    check_parity,
    replay,
)
from chargeback_prediction.reason_codes import DisputeCategory, Network
from chargeback_prediction.synthetic import GeneratorConfig, SyntheticDataset, generate
from chargeback_prediction.synthetic.schema import CardUpdateSource, Plan, TransactionKind

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(GeneratorConfig(n_customers=800, seed=7))


def _store(*, created: datetime = T0 - timedelta(days=400)) -> OnlineFeatureStore:
    store = OnlineFeatureStore()
    store.register_customer(
        CustomerRecord(
            customer_id="c1",
            created_at=created,
            country="US",
            email_domain_type="freemail",
            bin_country="GB",
        )
    )
    return store


def _auth(at: datetime, **kwargs: object) -> Authorization:
    fields: dict[str, object] = {
        "transaction_id": f"t{at.timestamp():.0f}",
        "customer_id": "c1",
        "subscription_id": None,
        "created_at": at,
        "kind": TransactionKind.ONE_OFF,
        "amount_cents": 1_000,
        "network": Network.VISA,
        "bin_country": "GB",
        "ip_country": "US",
    }
    fields.update(kwargs)
    return Authorization(**fields)  # type: ignore[arg-type]


def _features(store: OnlineFeatureStore, at: datetime, **kwargs: object) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, store.features(_auth(at, **kwargs)), strict=True))


# ------------------------------------------------------------------ parity


@pytest.mark.parametrize("seed", [7, 19, 2024])
def test_online_features_match_batch_for_every_approved_charge(seed: int) -> None:
    ds = generate(GeneratorConfig(n_customers=600, seed=seed))
    report = check_parity(ds)
    assert report.rows == len(build_features(ds)) > 1_000
    assert report.ok, report.render()
    # Counts, flags and timestamps are exact; only dollar sums carry float rounding.
    inexact = {name for name, diff in report.max_abs_diff.items() if diff > 0}
    assert inexact <= {"approved_usd_24h"}
    assert report.max_abs_diff["approved_usd_24h"] < 1e-9


def test_parity_holds_on_a_snapshot_with_open_labels(dataset: SyntheticDataset) -> None:
    mid = dataset.transactions[len(dataset.transactions) // 2].created_at
    table = build_features(dataset, observed_until=mid)
    report = check_parity(dataset, table)
    assert report.ok
    assert report.rows == len(table)


def test_parity_reports_skew_and_missing_rows(dataset: SyntheticDataset) -> None:
    table = build_features(dataset)
    first, *rest = table.rows
    idx = FEATURE_NAMES.index("attempts_24h")
    skewed = dataclasses.replace(
        first, values=(*first.values[:idx], first.values[idx] + 1, *first.values[idx + 1 :])
    )
    ghost = dataclasses.replace(first, transaction_id="txn_ghost")
    bad = dataclasses.replace(table, rows=(skewed, *rest, ghost))

    report = check_parity(dataset, bad)
    assert not report.ok
    assert report.mismatch_count == 1
    (m,) = report.mismatches
    assert (m.transaction_id, m.feature, m.batch - m.online) == (
        first.transaction_id,
        "attempts_24h",
        1,
    )
    assert report.missing == ("txn_ghost",)
    text = report.render()
    assert "PARITY FAILED" in text
    assert "attempts_24h" in text


def test_mismatch_list_is_capped(dataset: SyntheticDataset) -> None:
    table = build_features(dataset)
    shifted = [
        dataclasses.replace(row, values=tuple(v + 1 for v in row.values)) for row in table.rows[:5]
    ]
    report = check_parity(dataset, dataclasses.replace(table, rows=tuple(shifted)))
    assert report.mismatch_count == 5 * len(FEATURE_NAMES)
    assert len(report.mismatches) == 50


def test_replay_orders_entities_before_activity(dataset: SyntheticDataset) -> None:
    events = replay(dataset)
    assert len(events) > len(dataset.transactions)
    assert all(a.at <= b.at for a, b in pairwise(events))
    seen_customers: set[str] = set()
    for e in events:
        if isinstance(e, CustomerCreated):
            seen_customers.add(e.customer.customer_id)
        elif isinstance(e, SubscriptionStarted | AttemptRecorded):
            cid = (
                e.customer_id if isinstance(e, SubscriptionStarted) else e.authorization.customer_id
            )
            assert cid in seen_customers


def test_from_dataset_stops_at_until(dataset: SyntheticDataset) -> None:
    full = OnlineFeatureStore.from_dataset(dataset).stats()
    assert full.events == len(replay(dataset))
    mid = dataset.transactions[len(dataset.transactions) // 2].created_at
    partial = OnlineFeatureStore.from_dataset(dataset, until=mid).stats()
    assert partial.latest_event_at is not None
    assert partial.latest_event_at <= mid
    assert partial.events < full.events


def test_customer_record_drops_the_persona_label(dataset: SyntheticDataset) -> None:
    record = CustomerRecord.from_customer(dataset.customers[0])
    assert not hasattr(record, "persona")


# ------------------------------------------------------------- window semantics


def test_windows_are_half_open_at_the_charge_time() -> None:
    store = _store()
    hour_ago = T0 - timedelta(hours=1)
    store.record_attempt(_auth(hour_ago - timedelta(seconds=1)), approved=False)  # just outside
    store.record_attempt(_auth(hour_ago), approved=True)  # boundary: inside [t-1h, t)
    store.record_attempt(_auth(T0, amount_cents=99_900), approved=True)  # same instant: excluded
    f = _features(store, T0)
    assert f["attempts_1h"] == 1
    assert f["attempts_24h"] == 2
    assert f["declines_24h"] == 1
    assert f["approved_usd_24h"] == 10.0
    assert f["days_since_prev_attempt"] == pytest.approx(1 / 24)


def test_same_timestamp_events_are_invisible_to_each_other() -> None:
    store = _store()
    earlier = T0 - timedelta(days=2)
    store.record_attempt(_auth(earlier), approved=True)
    store.record_attempt(_auth(T0), approved=False)
    store.record_dispute("c1", T0, DisputeCategory.FRAUD)
    store.record_card_update("c1", T0, CardUpdateSource.CUSTOMER)
    f = _features(store, T0)
    assert f["attempts_7d"] == 1
    assert f["days_since_prev_attempt"] == pytest.approx(2.0)
    assert f["prior_disputes"] == f["prior_fraud_disputes"] == 0
    assert f["days_since_last_dispute"] == HISTORY_CAP_DAYS
    assert f["days_since_card_update"] == HISTORY_CAP_DAYS
    store.record_dispute("c1", T0, DisputeCategory.CONSUMER)  # a second one at the same instant
    assert _features(store, T0)["prior_disputes"] == 0
    later = _features(store, T0 + timedelta(days=1))
    assert later["prior_disputes"] == 2
    assert later["prior_fraud_disputes"] == 1
    assert later["customer_card_updates_90d"] == 1
    assert later["days_since_card_update"] == pytest.approx(1.0)


def test_card_update_and_dispute_features() -> None:
    store = _store()
    store.record_card_update("c1", T0 - timedelta(days=100), CardUpdateSource.ACCOUNT_UPDATER)
    store.record_card_update("c1", T0 - timedelta(days=10), CardUpdateSource.ACCOUNT_UPDATER)
    store.record_card_update("c1", T0 - timedelta(days=5), CardUpdateSource.CUSTOMER)
    store.record_dispute("c1", T0 - timedelta(days=3), DisputeCategory.FRAUD)
    store.record_dispute("c1", T0 - timedelta(days=2), DisputeCategory.CONSUMER)
    f = _features(store, T0)
    assert (f["au_updates_90d"], f["customer_card_updates_90d"]) == (1, 1)
    assert f["days_since_card_update"] == pytest.approx(5.0)
    assert (f["prior_disputes"], f["prior_fraud_disputes"]) == (2, 1)
    assert f["days_since_last_dispute"] == pytest.approx(2.0)


def test_subscription_history_and_cancel_request() -> None:
    store = _store()
    start = T0 - timedelta(days=60)
    store.start_subscription("s1", "c1", Plan.MONTHLY, start)
    sub = {"subscription_id": "s1", "ip_country": None}
    store.record_attempt(_auth(start, kind=TransactionKind.INITIAL, **sub), approved=True)
    renewal = start + timedelta(days=30)
    store.record_attempt(_auth(renewal, kind=TransactionKind.RENEWAL, **sub), approved=False)
    store.record_attempt(
        _auth(renewal + timedelta(days=3), kind=TransactionKind.RENEWAL, attempt=2, **sub),
        approved=True,
    )
    store.request_cancel("s1", T0)
    f = _features(store, T0, kind=TransactionKind.RENEWAL, **sub)
    assert f["is_renewal"] == 1
    assert f["subscription_age_days"] == pytest.approx(60.0)
    assert f["prior_approved_renewals"] == 1  # the initial charge is not a renewal
    assert f["prior_subscription_declines"] == 1
    assert f["charged_after_cancel_request"] == 0  # cancel at the same instant is not "before"
    assert f["ip_missing"] == 1
    assert f["ip_bin_mismatch"] == 0
    after = _features(store, T0 + timedelta(seconds=1), kind=TransactionKind.RENEWAL, **sub)
    assert after["charged_after_cancel_request"] == 1
    store.request_cancel("s1", T0 + timedelta(days=1))  # a second request keeps the first time
    assert (
        _features(store, T0 + timedelta(days=2), kind=TransactionKind.RENEWAL, **sub)[
            "charged_after_cancel_request"
        ]
        == 1
    )


def test_static_account_features() -> None:
    store = _store(created=T0 - timedelta(days=12))
    f = _features(store, T0, ip_country="GB", network=Network.MASTERCARD, amount_cents=4_999)
    assert f["account_age_days"] == pytest.approx(12.0)
    assert (f["email_freemail"], f["email_disposable"]) == (1, 0)
    assert f["billing_bin_mismatch"] == 1  # US billing, GB card
    assert f["ip_bin_mismatch"] == 0
    assert f["is_mastercard"] == 1
    assert f["amount_usd"] == 49.99
    assert f["days_since_prev_attempt"] == HISTORY_CAP_DAYS


def test_windows_evict_old_events_so_memory_stays_bounded() -> None:
    store = _store()
    for day in range(200):
        store.record_card_update("c1", T0 + timedelta(days=day), CardUpdateSource.CUSTOMER)
        for hour in (1, 5, 9):
            at = T0 + timedelta(days=day, hours=hour)
            store.record_attempt(_auth(at), approved=hour != 5)
    stats = store.stats()
    assert stats.events == 1 + 200 * 4
    # attempts keep 7 days, declines 30 days, approved dollars 1 day, card updates 90 days.
    assert stats.buffered_window_entries <= 8 * 3 + 31 + 2 * 2 + 91
    f = _features(store, T0 + timedelta(days=200))
    assert f["attempts_7d"] == 7 * 3
    assert f["declines_30d"] == 30
    assert f["customer_card_updates_90d"] == 90


def test_window_rejects_queries_longer_than_its_horizon() -> None:
    window = _Window(timedelta(days=1))
    window.add(T0)
    with pytest.raises(ValueError, match="exceeds horizon"):
        window.count(T0, timedelta(days=2))


# ----------------------------------------------------------- ordering and errors


def test_late_events_and_authorizations_are_rejected() -> None:
    store = _store()
    store.record_attempt(_auth(T0), approved=True)
    with pytest.raises(OutOfOrderEventError, match="older than customer 'c1'"):
        store.record_dispute("c1", T0 - timedelta(seconds=1), DisputeCategory.FRAUD)
    with pytest.raises(OutOfOrderEventError, match="authorization"):
        store.features(_auth(T0 - timedelta(minutes=1)))
    store.features(_auth(T0))  # the same instant is fine
    with pytest.raises(OutOfOrderEventError):
        store.start_subscription("s1", "c1", Plan.ANNUAL, T0 - timedelta(days=1))


def test_unknown_and_duplicate_entities() -> None:
    store = _store()
    with pytest.raises(DuplicateEntityError):
        store.register_customer(
            CustomerRecord("c1", T0, "US", "corporate", "US"),
        )
    with pytest.raises(UnknownEntityError, match="customer 'nope'"):
        store.features(_auth(T0, customer_id="nope"))
    with pytest.raises(UnknownEntityError, match="subscription 's9'"):
        store.request_cancel("s9", T0)
    store.start_subscription("s1", "c1", Plan.MONTHLY, T0)
    with pytest.raises(DuplicateEntityError):
        store.start_subscription("s1", "c1", Plan.MONTHLY, T0)
    store.register_customer(CustomerRecord("c2", T0, "US", "corporate", "US"))
    with pytest.raises(UnknownEntityError, match="does not belong"):
        store.features(
            _auth(T0, customer_id="c2", subscription_id="s1", kind=TransactionKind.RENEWAL)
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        store.record_card_update("c1", T0.replace(tzinfo=None), CardUpdateSource.CUSTOMER)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"created_at": T0.replace(tzinfo=None)}, "timezone-aware"),
        ({"amount_cents": -1}, "non-negative"),
        ({"attempt": 0}, "attempt"),
        ({"kind": TransactionKind.RENEWAL}, "subscription_id is required"),
        ({"subscription_id": "s1"}, "must be absent"),
    ],
)
def test_authorization_validation(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _auth(T0, **override)


def test_store_is_safe_under_concurrent_writes_and_reads() -> None:
    store = _store()
    errors: list[BaseException] = []
    lock = threading.Lock()
    clock = iter(T0 + timedelta(seconds=i) for i in range(10_000))

    def writer() -> None:
        try:
            for _ in range(500):
                with lock:  # events for one customer must be in order; the store's lock is
                    at = next(clock)  # what is under test, not the caller's ordering
                    store.record_attempt(_auth(at), approved=True)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(500):
                store.features(_auth(T0 + timedelta(days=1)))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=f) for f in (writer, writer, reader, reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert _features(store, T0 + timedelta(days=1))["attempts_24h"] == 1_000


# ------------------------------------------------------------------------- CLI


def test_cli_features_check_online(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    assert main(["generate", "--customers", "300", "--seed", "5", "--out", str(data)]) == 0
    args = ["features", "--data", str(data), "--out", str(tmp_path / "f.csv"), "--check-online"]
    assert main(args) == 0
    assert "PARITY OK" in capsys.readouterr().out

    failing = ParityReport(rows=1, max_abs_diff={}, mismatches=(), mismatch_count=3, missing=())
    monkeypatch.setattr(online_mod, "check_parity", lambda *a, **k: failing)
    assert main(args) == 1
    assert "PARITY FAILED" in capsys.readouterr().out
