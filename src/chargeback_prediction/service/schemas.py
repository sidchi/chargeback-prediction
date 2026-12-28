"""Request and response schemas for the scoring service.

The feature payload is spelled out field by field rather than generated from the catalog at
import time. That keeps the HTTP contract readable in code review and in the OpenAPI docs, and
makes any catalog change a deliberate API change: ``tests/test_service.py`` fails if
:class:`TransactionFeatures` and :data:`~chargeback_prediction.features.FEATURES` drift apart
in name, order or type.

``/v1/score`` scores a feature vector built elsewhere (the batch pipeline, or a caller's own
feature store). ``/v1/score/authorization`` scores a raw authorization: the service computes
the point-in-time features itself from its online feature store, which ``/v1/events`` keeps
current with sign-ups, attempt outcomes, card updates and disputes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from chargeback_prediction.features import FEATURES
from chargeback_prediction.features.online import (
    Authorization,
    CustomerRecord,
    OnlineFeatureStore,
)
from chargeback_prediction.reason_codes import Network
from chargeback_prediction.reasoning.run import parse_reason_code
from chargeback_prediction.synthetic.schema import CardUpdateSource, Plan, TransactionKind

MAX_BATCH = 1_000
"""Largest ``/v1/score`` batch. Scoring is one vectorised ``predict_proba`` call per batch."""

MAX_COLUMNAR_BATCH = 50_000
"""Largest ``/v1/score:batch`` request. The columnar body carries no per-row object, so it is
bounded by payload size (about 10 MB of JSON at this limit), not by validation cost."""

MAX_TOP_K = 10

_DESCRIPTIONS = {f.name: f.description for f in FEATURES}

Flag = Annotated[int, Field(ge=0, le=1)]
"""0 or 1."""
Count = Annotated[int, Field(ge=0)]
"""Non-negative integer count of prior events."""
Numeric = Annotated[float, Field(ge=0, allow_inf_nan=False)]
"""Continuous, non-negative, finite."""


def _f(name: str) -> Any:
    return Field(description=_DESCRIPTIONS[name])


class TransactionFeatures(BaseModel):
    """All model inputs for one transaction, as built by ``cbp features`` (see docs/features.md).

    Every field is required and unknown fields are rejected: a typo'd or missing feature must
    fail loudly, not be silently scored as zero.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    amount_usd: Numeric = _f("amount_usd")
    is_initial: Flag = _f("is_initial")
    is_renewal: Flag = _f("is_renewal")
    is_one_off: Flag = _f("is_one_off")
    is_mastercard: Flag = _f("is_mastercard")
    attempt: Count = _f("attempt")
    account_age_days: Numeric = _f("account_age_days")
    email_disposable: Flag = _f("email_disposable")
    email_freemail: Flag = _f("email_freemail")
    ip_missing: Flag = _f("ip_missing")
    ip_bin_mismatch: Flag = _f("ip_bin_mismatch")
    billing_bin_mismatch: Flag = _f("billing_bin_mismatch")
    attempts_1h: Count = _f("attempts_1h")
    attempts_24h: Count = _f("attempts_24h")
    attempts_7d: Count = _f("attempts_7d")
    declines_24h: Count = _f("declines_24h")
    declines_30d: Count = _f("declines_30d")
    approved_usd_24h: Numeric = _f("approved_usd_24h")
    days_since_prev_attempt: Numeric = _f("days_since_prev_attempt")
    au_updates_90d: Count = _f("au_updates_90d")
    customer_card_updates_90d: Count = _f("customer_card_updates_90d")
    days_since_card_update: Numeric = _f("days_since_card_update")
    plan_is_annual: Flag = _f("plan_is_annual")
    subscription_age_days: Numeric = _f("subscription_age_days")
    prior_approved_renewals: Count = _f("prior_approved_renewals")
    prior_subscription_declines: Count = _f("prior_subscription_declines")
    charged_after_cancel_request: Flag = _f("charged_after_cancel_request")
    prior_disputes: Count = _f("prior_disputes")
    prior_fraud_disputes: Count = _f("prior_fraud_disputes")
    days_since_last_dispute: Numeric = _f("days_since_last_dispute")

    def vector(self, names: tuple[str, ...]) -> list[float]:
        """Values in the model's column order."""
        return [float(getattr(self, n)) for n in names]


TransactionId = Annotated[str, Field(min_length=1, max_length=128, examples=["txn_00013396"])]


class TransactionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: TransactionId
    features: TransactionFeatures


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionIn] = Field(min_length=1, max_length=MAX_BATCH)

    @model_validator(mode="after")
    def _unique_ids(self) -> ScoreRequest:
        seen: set[str] = set()
        for t in self.transactions:
            if t.transaction_id in seen:
                raise ValueError(f"duplicate transaction_id {t.transaction_id!r}")
            seen.add(t.transaction_id)
        return self


Label = Literal["clean", "dispute"]
DecisionBand = Literal["approve", "block", "review"]

_SET_DESCRIPTION = (
    "Conformal prediction set: the labels that remain plausible at the calibrated levels. Null "
    "when the model has no calibration."
)
_BAND_DESCRIPTION = (
    "Advisory decision implied by the set: approve ({clean}), block ({dispute}), or review "
    "(both labels, or neither)."
)


class ConformalInfo(BaseModel):
    """The calibration behind every prediction set in a response."""

    calibration_id: str = Field(description="Content hash of the thresholds, for audit trails.")
    alpha_dispute: float = Field(description="Target miss rate on disputed charges.")
    alpha_clean: float = Field(description="Target miss rate on clean charges.")
    dispute_cutoff: float = Field(description="'dispute' is in the set at or above this score.")
    clean_cutoff: float = Field(description="'clean' is in the set at or below this score.")
    calibration_start: datetime
    calibration_end: datetime = Field(description="Exclusive.")
    calibration_disputes: int
    calibration_clean: int


class Score(BaseModel):
    transaction_id: str
    probability: float = Field(description="Calibrated probability that a dispute is filed.")
    relative_risk: float = Field(
        description="probability / baseline_probability: how many times riskier than a "
        "typical transaction."
    )
    prediction_set: list[Label] | None = Field(default=None, description=_SET_DESCRIPTION)
    band: DecisionBand | None = Field(default=None, description=_BAND_DESCRIPTION)


class ScoreResponse(BaseModel):
    model_id: str = Field(description="Model kind and artifact hash, for audit trails.")
    baseline_probability: float
    results: list[Score]
    conformal: ConformalInfo | None = None


class BatchScoreRequest(BaseModel):
    """Feature vectors as a table: one shared header, one number list per transaction.

    Compared with ``/v1/score``, the 30 feature names are sent once instead of once per row
    (about a quarter of the bytes) and nothing is validated field by field in Python: the
    whole matrix is range-checked with numpy after parsing. Same rules as
    :class:`TransactionFeatures`: every feature present, none unknown, flags 0/1, counts
    non-negative integers, the rest finite and non-negative.
    """

    model_config = ConfigDict(extra="forbid")

    columns: list[str] = Field(
        min_length=1,
        description="Feature names, naming what each position of every row holds. Any order, "
        "but exactly the model's features (see /v1/model).",
    )
    transaction_ids: list[TransactionId] = Field(
        min_length=1, max_length=MAX_COLUMNAR_BATCH, description="One unique id per row."
    )
    rows: list[list[float]] = Field(
        min_length=1,
        max_length=MAX_COLUMNAR_BATCH,
        description="Feature values: rows[i] belongs to transaction_ids[i], ordered as columns.",
    )

    @model_validator(mode="after")
    def _consistent_shape(self) -> BatchScoreRequest:
        if len(self.rows) != len(self.transaction_ids):
            raise ValueError(
                f"{len(self.rows)} rows but {len(self.transaction_ids)} transaction_ids"
            )
        width = len(self.columns)
        for i, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError(f"rows[{i}] has {len(row)} values, expected {width} (columns)")
        if len(set(self.transaction_ids)) != len(self.transaction_ids):
            raise ValueError("duplicate transaction_id")
        return self


class BatchScoreResponse(BaseModel):
    """Scores as parallel arrays: ``probabilities[i]`` belongs to ``transaction_ids[i]``."""

    model_id: str = Field(description="Model kind and artifact hash, for audit trails.")
    baseline_probability: float
    transaction_ids: list[str]
    probabilities: list[float] = Field(
        description="Calibrated probability that a dispute is filed."
    )
    relative_risks: list[float] = Field(description="probability / baseline_probability.")
    prediction_sets: list[list[Label]] | None = Field(default=None, description=_SET_DESCRIPTION)
    bands: list[DecisionBand] | None = Field(default=None, description=_BAND_DESCRIPTION)
    conformal: ConformalInfo | None = None


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction: TransactionIn
    top_k: int = Field(default=3, ge=0, le=MAX_TOP_K, description="Factors to return.")
    reason_code: str | None = Field(
        default=None,
        description="If the transaction was disputed, e.g. 'visa:13.2' or 'mastercard:4837': "
        "adds a risk rationale and representment strategy.",
        examples=["visa:13.2"],
    )

    @field_validator("reason_code")
    @classmethod
    def _known_reason_code(cls, value: str | None) -> str | None:
        if value is not None:
            parse_reason_code(value)  # raises ValueError -> 422
        return value


class FactorOut(BaseModel):
    feature: str
    value: float
    display_value: str
    shap_log_odds: float
    odds_multiplier: float
    direction: str = Field(description="'raises' or 'lowers'.")
    description: str


class RationaleOut(BaseModel):
    reason_code: str
    reason_title: str
    strategy: str
    playbook_strategy: str
    confidence: str
    rationale: str
    key_factors: list[str]
    evidence: list[str] = Field(description="From the rule-based playbook, never the LLM.")
    source: str = Field(description="'llm', or 'fallback' when the LLM failed validation.")
    provider: str
    warnings: list[str]


class ExplainResponse(BaseModel):
    model_id: str
    transaction_id: str
    probability: float
    baseline_probability: float
    relative_risk: float
    base_log_odds: float
    factors: list[FactorOut]
    other_features_log_odds: float = Field(
        description="Combined contribution of every feature not listed in factors."
    )
    summary: str
    rationale: RationaleOut | None = None


class OnlineInfo(BaseModel):
    """The online feature store behind ``/v1/score/authorization``."""

    customers: int
    subscriptions: int
    events_applied: int
    buffered_window_entries: int = Field(
        description="Entries held in sliding windows across all customers (memory driver)."
    )
    latest_event_at: datetime | None


class ShadowInfo(BaseModel):
    """The challenger shadow-scoring ``/v1/score`` traffic. Its scores are never returned."""

    model_id: str
    kind: str
    registry_version: str | None
    records_written: int = Field(description="Shadow records written since startup.")
    failures: int = Field(description="Batches the challenger failed to score since startup.")


class ModelInfo(BaseModel):
    model_id: str
    kind: str
    label: str
    features: list[str]
    baseline_probability: float
    background_rows: int
    llm_provider: str
    version: str
    registry_version: str | None = Field(
        default=None, description="Registry version of the champion, when served from one."
    )
    shadow: ShadowInfo | None = None
    online: OnlineInfo | None = Field(
        default=None, description="The online feature store, when one is configured."
    )
    conformal: ConformalInfo | None = Field(
        default=None, description="Conformal calibration of the champion, if it has one."
    )


class Health(BaseModel):
    status: str


# --------------------------------------------------------------------- online scoring
#
# ``/v1/score/authorization`` takes a raw authorization instead of a feature vector and
# computes the features from the service's online feature store, which ``/v1/events`` keeps
# current. See docs/online-features.md.

CustomerId = Annotated[str, Field(min_length=1, max_length=128, examples=["cus_000123"])]
SubscriptionId = Annotated[str, Field(min_length=1, max_length=128, examples=["sub_000456"])]
CountryCode = Annotated[str, Field(pattern=r"^[A-Z]{2}$", examples=["US"])]


class AuthorizationIn(BaseModel):
    """A charge about to be authorized, as the payment flow sees it (no outcome yet)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_id: TransactionId
    customer_id: CustomerId
    subscription_id: SubscriptionId | None = Field(
        default=None, description="Required for initial and renewal charges; absent for one-off."
    )
    created_at: AwareDatetime = Field(description="Authorization time, with a UTC offset.")
    kind: TransactionKind
    amount_cents: int = Field(ge=0, examples=[1299])
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    network: Network
    bin_country: CountryCode = Field(description="Card issuing country, from the BIN.")
    ip_country: CountryCode | None = Field(
        default=None, description="Customer IP country; absent for merchant-initiated charges."
    )
    attempt: int = Field(default=1, ge=1, description="2+ for a retry after a soft decline.")

    @model_validator(mode="after")
    def _subscription_matches_kind(self) -> AuthorizationIn:
        if (self.kind is TransactionKind.ONE_OFF) != (self.subscription_id is None):
            raise ValueError(
                "subscription_id is required for initial and renewal charges and must be "
                "absent for one-off purchases"
            )
        return self

    def to_authorization(self) -> Authorization:
        return Authorization(**self.model_dump())


class AuthorizationScoreResponse(BaseModel):
    model_id: str
    transaction_id: str
    probability: float
    baseline_probability: float
    relative_risk: float
    features: TransactionFeatures = Field(
        description="The vector the online store computed and the model scored, for audit."
    )
    prediction_set: list[Label] | None = Field(default=None, description=_SET_DESCRIPTION)
    band: DecisionBand | None = Field(default=None, description=_BAND_DESCRIPTION)
    conformal: ConformalInfo | None = None


class CustomerCreatedIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["customer_created"]
    customer_id: CustomerId
    created_at: AwareDatetime
    country: CountryCode = Field(description="Billing country on the account.")
    email_domain_type: Literal["freemail", "corporate", "disposable"]
    bin_country: CountryCode

    def apply(self, store: OnlineFeatureStore) -> None:
        store.register_customer(
            CustomerRecord(
                customer_id=self.customer_id,
                created_at=self.created_at,
                country=self.country,
                email_domain_type=self.email_domain_type,
                bin_country=self.bin_country,
            )
        )


class SubscriptionStartedIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["subscription_started"]
    subscription_id: SubscriptionId
    customer_id: CustomerId
    plan: Plan
    started_at: AwareDatetime

    def apply(self, store: OnlineFeatureStore) -> None:
        store.start_subscription(self.subscription_id, self.customer_id, self.plan, self.started_at)


class CancelRequestedIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["cancel_requested"]
    subscription_id: SubscriptionId
    at: AwareDatetime

    def apply(self, store: OnlineFeatureStore) -> None:
        store.request_cancel(self.subscription_id, self.at)


class AttemptIn(BaseModel):
    """The outcome of an authorization: send it after the processor answers."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["attempt"]
    authorization: AuthorizationIn
    approved: bool

    def apply(self, store: OnlineFeatureStore) -> None:
        store.record_attempt(self.authorization.to_authorization(), approved=self.approved)


class CardUpdatedIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["card_updated"]
    customer_id: CustomerId
    at: AwareDatetime
    source: CardUpdateSource

    def apply(self, store: OnlineFeatureStore) -> None:
        store.record_card_update(self.customer_id, self.at, self.source)


class DisputeFiledIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["dispute_filed"]
    customer_id: CustomerId
    filed_at: AwareDatetime
    reason_code: str = Field(examples=["visa:13.2"])

    @field_validator("reason_code")
    @classmethod
    def _known_reason_code(cls, value: str) -> str:
        parse_reason_code(value)  # raises ValueError -> 422
        return value

    def apply(self, store: OnlineFeatureStore) -> None:
        category = parse_reason_code(self.reason_code).category
        store.record_dispute(self.customer_id, self.filed_at, category)


EventIn = Annotated[
    CustomerCreatedIn
    | SubscriptionStartedIn
    | CancelRequestedIn
    | AttemptIn
    | CardUpdatedIn
    | DisputeFiledIn,
    Field(discriminator="type"),
]
"""One event for the online feature store, tagged by ``type``."""


class EventAccepted(BaseModel):
    type: str
    events_applied: int = Field(description="Events the store has applied since startup.")
