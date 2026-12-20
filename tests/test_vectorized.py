"""The vectorised feature pipeline must agree with the reference one, row for row."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from chargeback_prediction.features import FEATURE_NAMES, FeatureTable, build_features
from chargeback_prediction.features.vectorized import (
    FeatureFrame,
    build_feature_frame,
    build_features_vectorized,
)
from chargeback_prediction.reason_codes import DisputeCategory, Network
from chargeback_prediction.synthetic import (
    CardUpdate,
    CardUpdateSource,
    Customer,
    Dispute,
    GeneratorConfig,
    Persona,
    Plan,
    Subscription,
    SyntheticDataset,
    Transaction,
    TransactionKind,
    generate,
)

T0 = datetime(2025, 3, 1, 12, 0, tzinfo=UTC)
# Dollar sums are accumulated differently (integer cents vs. float dollars): ~1e-13 apart.
EXACT = [n for n in FEATURE_NAMES if n != "approved_usd_24h"]


def assert_same(reference: FeatureTable, frame: FeatureFrame) -> None:
    assert frame.observed_until == reference.observed_until
    assert list(frame.transaction_ids) == [r.transaction_id for r in reference]
    assert list(frame.customer_ids) == [r.customer_id for r in reference]
    assert list(frame.created_at) == [r.created_at for r in reference]
    assert frame.disputed.tolist() == [r.disputed for r in reference]
    assert list(frame.reason_codes) == [r.reason_code for r in reference]
    assert list(frame.dispute_categories) == [r.dispute_category for r in reference]
    assert frame.label_mature.tolist() == [r.label_mature for r in reference]
    expected = np.array([r.values for r in reference]).reshape(-1, len(FEATURE_NAMES))
    assert frame.X.shape == expected.shape
    for name in FEATURE_NAMES:
        j = FEATURE_NAMES.index(name)
        if name in EXACT:
            np.testing.assert_array_equal(frame.X[:, j], expected[:, j], err_msg=name)
        else:
            np.testing.assert_allclose(frame.X[:, j], expected[:, j], rtol=1e-12, err_msg=name)


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(GeneratorConfig(n_customers=1_500, seed=21))


def test_matches_reference_on_the_synthetic_dataset(dataset: SyntheticDataset) -> None:
    assert_same(build_features(dataset), build_feature_frame(dataset))


def test_matches_reference_with_an_earlier_snapshot(dataset: SyntheticDataset) -> None:
    cutoff = dataset.transactions[-1].created_at - timedelta(days=75)
    assert_same(
        build_features(dataset, observed_until=cutoff),
        build_feature_frame(dataset, observed_until=cutoff),
    )


def test_drop_in_table_is_identical_for_csv_output(dataset: SyntheticDataset, tmp_path) -> None:  # type: ignore[no-untyped-def]
    ref, vec = tmp_path / "ref.csv", tmp_path / "vec.csv"
    build_features(dataset).write_csv(ref)
    build_features_vectorized(dataset).write_csv(vec)
    assert ref.read_text() == vec.read_text()


# ------------------------------------------------------------ hand-built edge cases


def _customer(**kw: object) -> Customer:
    return replace(
        Customer(
            customer_id="cus_1",
            created_at=T0 - timedelta(days=100),
            country="US",
            email_domain_type="corporate",
            card_network=Network.VISA,
            card_bin="411111",
            bin_country="US",
            persona=Persona.GOOD,
        ),
        **kw,  # type: ignore[arg-type]
    )


_n = 0


def _txn(at: datetime, **kw: object) -> Transaction:
    global _n
    _n += 1
    return replace(
        Transaction(
            transaction_id=f"txn_{_n:05d}",
            customer_id="cus_1",
            subscription_id=None,
            created_at=at,
            kind=TransactionKind.ONE_OFF,
            amount_cents=2500,
            currency="USD",
            network=Network.VISA,
            bin_country="US",
            ip_country="US",
            attempt=1,
            approved=True,
            decline_code=None,
        ),
        **kw,  # type: ignore[arg-type]
    )


def _ds(txns: list[Transaction], **kw: object) -> SyntheticDataset:
    base: dict[str, object] = {
        "customers": (_customer(),),
        "subscriptions": (),
        "card_updates": (),
        "disputes": (),
    }
    base.update(kw)
    return SyntheticDataset(
        transactions=tuple(sorted(txns, key=lambda t: t.created_at)),
        **base,  # type: ignore[arg-type]
    )


def test_window_boundaries_and_simultaneous_events_are_strict() -> None:
    target = _txn(T0)
    events = [
        _txn(T0 - timedelta(hours=1)),  # exactly on the 1h boundary: inside [t-1h, t)
        _txn(T0 - timedelta(hours=1, microseconds=1)),  # one microsecond outside
        _txn(T0 - timedelta(days=1), approved=False, decline_code="51"),
        _txn(T0 - timedelta(days=7)),
        _txn(T0 - timedelta(days=30), approved=False, decline_code="51"),
        _txn(T0),  # simultaneous with the target: invisible to it
        _txn(T0 + timedelta(minutes=5)),  # the future
    ]
    ds = _ds([target, *events])
    assert_same(build_features(ds), build_feature_frame(ds))


def test_prior_disputes_card_updates_and_never_values() -> None:
    first, second, target = _txn(T0 - timedelta(days=50)), _txn(T0 - timedelta(days=20)), _txn(T0)
    disputes = tuple(
        Dispute(
            dispute_id=f"dp_{i}",
            transaction_id=t.transaction_id,
            customer_id="cus_1",
            network=Network.VISA,
            reason_code="visa:10.4" if i == 0 else "visa:13.1",
            category=DisputeCategory.FRAUD if i == 0 else DisputeCategory.CONSUMER,
            filed_at=filed,
            amount_cents=t.amount_cents,
            is_friendly_fraud=False,
        )
        for i, (t, filed) in enumerate(
            [(first, T0 - timedelta(days=10)), (second, T0 + timedelta(days=3))]
        )
    )
    updates = (
        CardUpdate("cus_1", T0 - timedelta(days=89), CardUpdateSource.ACCOUNT_UPDATER),
        CardUpdate("cus_1", T0 - timedelta(days=91), CardUpdateSource.CUSTOMER),
        CardUpdate("cus_1", T0 - timedelta(days=2), CardUpdateSource.CUSTOMER),
    )
    ds = _ds([first, second, target], disputes=disputes, card_updates=updates)
    assert_same(build_features(ds), build_feature_frame(ds))
    ds = _ds([target])  # no history at all: the "never" caps
    assert_same(build_features(ds), build_feature_frame(ds))


def test_subscription_features_and_cancel_request() -> None:
    sub = Subscription(
        subscription_id="sub_1",
        customer_id="cus_1",
        plan=Plan.ANNUAL,
        price_cents=9900,
        started_at=T0 - timedelta(days=400),
        cancel_requested_at=T0 - timedelta(days=3),
    )
    uncancelled = replace(sub, subscription_id="sub_2", cancel_requested_at=None, plan=Plan.MONTHLY)
    kw = {"subscription_id": "sub_1", "kind": TransactionKind.RENEWAL}
    txns = [
        _txn(T0 - timedelta(days=60), **kw),
        _txn(T0 - timedelta(days=30), approved=False, decline_code="51", **kw),
        _txn(T0 - timedelta(days=29), **kw),
        _txn(T0, ip_country=None, **kw),
        _txn(T0 + timedelta(days=1), subscription_id="sub_2", kind=TransactionKind.INITIAL),
    ]
    ds = _ds(txns, subscriptions=(sub, uncancelled))
    assert_same(build_features(ds), build_feature_frame(ds))


def test_mixed_customers_networks_and_geo() -> None:
    other = _customer(
        customer_id="cus_2", email_domain_type="disposable", country="GB", bin_country="US"
    )
    third = _customer(customer_id="cus_3", email_domain_type="freemail")
    txns = [
        _txn(
            T0 + timedelta(minutes=i),
            customer_id=cid,
            network=net,
            ip_country=ip,
            attempt=i % 3 + 1,
        )
        for i, (cid, net, ip) in enumerate(
            [
                ("cus_1", Network.VISA, "US"),
                ("cus_2", Network.MASTERCARD, "DE"),
                ("cus_3", Network.VISA, None),
                ("cus_2", Network.VISA, "GB"),
                ("cus_1", Network.MASTERCARD, "US"),
            ]
        )
    ]
    ds = _ds(txns, customers=(_customer(), other, third))
    assert_same(build_features(ds), build_feature_frame(ds))


def test_rows_after_the_snapshot_are_excluded_and_labels_immature() -> None:
    old, recent, future = _txn(T0 - timedelta(days=200)), _txn(T0 - timedelta(days=5)), _txn(T0)
    ds = _ds([old, recent, future])
    cutoff = T0 - timedelta(days=1)
    frame = build_feature_frame(ds, observed_until=cutoff)
    assert list(frame.transaction_ids) == [old.transaction_id, recent.transaction_id]
    assert frame.label_mature.tolist() == [True, False]
    assert_same(build_features(ds, observed_until=cutoff), frame)


def test_input_errors_match_the_reference() -> None:
    with pytest.raises(ValueError, match="no events"):
        build_feature_frame(_ds([]))
    with pytest.raises(ValueError, match="timezone-aware"):
        build_feature_frame(_ds([_txn(T0)]), observed_until=datetime(2025, 6, 1))
    with pytest.raises(KeyError):
        build_feature_frame(_ds([_txn(T0, customer_id="cus_missing")]))
    with pytest.raises(KeyError):
        build_feature_frame(_ds([_txn(T0, subscription_id="sub_missing")]))


def test_events_of_unknown_customers_are_ignored() -> None:
    ghost = _txn(
        T0 - timedelta(hours=2), customer_id="cus_ghost", approved=False, decline_code="51"
    )
    ds = _ds([ghost, _txn(T0)])
    assert_same(build_features(ds), build_feature_frame(ds))


def test_frame_to_table_round_trips_types() -> None:
    ds = _ds([_txn(T0)])
    table = build_feature_frame(ds).to_table()
    assert isinstance(table, FeatureTable)
    (row,) = table.rows
    assert all(isinstance(v, float) for v in row.values)
    assert row.disputed is False
