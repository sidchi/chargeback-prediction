"""Synthetic representment outcomes: what the issuer decides when the merchant fights.

The dataset records disputes, not what happened when a merchant responded to them, so this
module adds that layer. It is a **separate, seeded pass** over the disputes and their assembled
packets rather than part of :func:`chargeback_prediction.synthetic.generate`: the generator's
random stream stays untouched, so every existing seed, test and committed report reproduces
byte for byte.

Two things are drawn for every dispute:

* ``would_win`` is the **potential outcome** if the merchant represented. It exists for every
  dispute, including ones the merchant never fought, and is what makes offline policy
  evaluation possible. A real merchant never observes it for disputes it accepted.
* ``represented`` is the **historical decision**, made by a rule that only looks at the packet's
  readiness. ``won`` is ``would_win`` where ``represented`` and ``None`` elsewhere: that is the
  only column a production system would have to train on.

Because the historical rule depends on the readiness verdict, which is a function of the model's
features, the missing outcomes are *missing at random given the features*. A model fitted on
represented disputes alone is therefore unbiased, provided every readiness level was
represented at least some of the time (the rule below keeps a small exploration rate on packets
it would normally accept, for exactly that reason).

The win probability itself comes from a hidden logistic model that is **richer than anything the
win-rate model can see**: it adds the dispute's ground-truth friendly-fraud label and an
issuer-specific noise term. Issuers do not know either, but real outcomes depend on things a
merchant never records, and a model that could recover the generating function exactly would make
every downstream number look better than reality. ``is_friendly_fraud`` is read here and
nowhere in the win-rate model.

The coefficients are illustrative, chosen to give plausible shapes (hard evidence such as Visa
CE 3.0 matters most; an adverse fact is nearly fatal), not calibrated to any network's actual
win rates.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType

import numpy as np

from chargeback_prediction.representment.packet import ExhibitStatus, Readiness, ResponsePacket
from chargeback_prediction.representment.requirements import ExhibitKind
from chargeback_prediction.synthetic.schema import Dispute

_BASE_LOGIT: Mapping[str, float] = MappingProxyType(
    {
        "visa:10.4": -3.2,
        "mastercard:4837": -2.9,
        "visa:13.1": -2.5,
        "visa:13.2": -2.8,
        "mastercard:4853": -2.6,
    }
)
_DEFAULT_BASE_LOGIT = -2.7

_REPRESENT_PROBABILITY: Mapping[Readiness, float] = MappingProxyType(
    {
        Readiness.READY: 0.95,
        Readiness.NEEDS_ATTACHMENTS: 0.90,
        Readiness.WEAK: 0.60,
        Readiness.DO_NOT_REPRESENT: 0.15,
    }
)

_HARD_EVIDENCE: Mapping[ExhibitKind, float] = MappingProxyType(
    {
        # Visa CE 3.0 shifts liability when it applies, so it is worth more than any other exhibit.
        ExhibitKind.CE3_PRIOR_TRANSACTIONS: 1.0,
        ExhibitKind.THREE_DS: 1.0,
    }
)


@dataclass(frozen=True, slots=True)
class OutcomeConfig:
    """Parameters of the hidden outcome model and the historical representment rule."""

    seed: int = 0
    found_effect: float = 0.7
    """Logit shift for a required exhibit the data supports."""
    optional_found_effect: float = 0.25
    weak_effect: float = -0.2
    missing_effect: float = -0.8
    adverse_effect: float = -4.0
    """A fact such as "charged after a cancellation request" all but guarantees a loss."""
    friendly_fraud_effect: float = 0.8
    """Hidden: a real purchase the cardholder benefited from is easier to defend than a
    stolen card, whatever the packet looks like."""
    amount_effect: float = -0.2
    """Per natural-log unit of the amount over $30: issuers scrutinise large disputes harder."""
    issuer_noise_sd: float = 0.6
    attach_probability: float = 0.8
    """Chance an analyst actually finds and attaches an exhibit that lives outside the data."""
    represent_probability: Mapping[Readiness, float] = field(
        default=_REPRESENT_PROBABILITY, compare=False
    )
    """The historical rule: chance of fighting a dispute, by readiness."""
    min_decision_days: int = 20
    """Earliest an issuer rules after the merchant responds."""
    max_decision_days: int = 75

    def __post_init__(self) -> None:
        if not 0.0 <= self.attach_probability <= 1.0:
            raise ValueError("attach_probability must be in [0, 1]")
        if self.issuer_noise_sd < 0:
            raise ValueError("issuer_noise_sd must be >= 0")
        if not 0 < self.min_decision_days <= self.max_decision_days:
            raise ValueError("need 0 < min_decision_days <= max_decision_days")
        if set(self.represent_probability) != set(Readiness) or any(
            not 0.0 <= p <= 1.0 for p in self.represent_probability.values()
        ):
            raise ValueError("represent_probability must give a probability for every Readiness")
        if any(p <= 0.0 for p in self.represent_probability.values()):
            raise ValueError(
                "represent_probability must be positive for every Readiness, or the outcomes "
                "for that readiness are never observed and no model can learn them"
            )


@dataclass(frozen=True, slots=True)
class RepresentmentOutcome:
    dispute_id: str
    filed_at: datetime
    resolved_at: datetime
    """When the issuer would rule if the merchant fought. Used to keep unresolved cases out of
    training; meaningful even for disputes the merchant accepted."""
    represented: bool
    won: bool | None
    """What a production system observes: the ruling, only where the merchant fought."""
    would_win: bool
    """Ground truth for evaluation only: the ruling had the merchant fought."""
    win_probability: float
    """Ground truth for evaluation only: the hidden model's probability for this dispute."""

    def __post_init__(self) -> None:
        if (self.won is None) == self.represented:
            raise ValueError("won must be set exactly when the dispute was represented")
        if self.won is not None and self.won != self.would_win:
            raise ValueError("an observed ruling must equal the potential outcome")


def simulate_outcomes(
    packets: Iterable[ResponsePacket],
    disputes: Iterable[Dispute],
    config: OutcomeConfig | None = None,
) -> dict[str, RepresentmentOutcome]:
    """One outcome per dispute, keyed by dispute id.

    Each dispute draws from its own generator seeded by ``(seed, dispute id)``, so an outcome
    does not depend on which other disputes are present or on their order.

    Raises:
        KeyError: if a packet has no matching dispute.
    """
    cfg = config or OutcomeConfig()
    by_id = {d.dispute_id: d for d in disputes}
    out: dict[str, RepresentmentOutcome] = {}
    for packet in packets:
        try:
            dispute = by_id[packet.dispute_id]
        except KeyError:
            raise KeyError(f"packet for unknown dispute {packet.dispute_id!r}") from None
        out[dispute.dispute_id] = _simulate_one(packet, dispute, cfg)
    return out


def _rng(seed: int, dispute_id: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(dispute_id.encode())])


def _simulate_one(
    packet: ResponsePacket, dispute: Dispute, cfg: OutcomeConfig
) -> RepresentmentOutcome:
    rng = _rng(cfg.seed, dispute.dispute_id)
    logit = _BASE_LOGIT.get(packet.reason.key, _DEFAULT_BASE_LOGIT)
    for e in packet.exhibits:
        status = e.status
        if status is ExhibitStatus.ATTACH:
            attached = rng.random() < cfg.attach_probability
            status = ExhibitStatus.FOUND if attached else ExhibitStatus.MISSING
        weight = _HARD_EVIDENCE.get(e.kind, 0.0)
        if status is ExhibitStatus.FOUND:
            logit += (cfg.found_effect if e.required else cfg.optional_found_effect) + weight
        elif status is ExhibitStatus.WEAK:
            logit += cfg.weak_effect
        elif e.required:
            logit += cfg.missing_effect
    if packet.adverse:
        logit += cfg.adverse_effect
    if dispute.is_friendly_fraud:
        logit += cfg.friendly_fraud_effect
    logit += cfg.amount_effect * math.log(max(dispute.amount_cents, 100) / 3_000)
    logit += rng.normal(0.0, cfg.issuer_noise_sd)
    probability = 1.0 / (1.0 + math.exp(-logit))

    would_win = bool(rng.random() < probability)
    represented = bool(rng.random() < cfg.represent_probability[packet.readiness])
    days = rng.uniform(cfg.min_decision_days, cfg.max_decision_days)
    return RepresentmentOutcome(
        dispute_id=dispute.dispute_id,
        filed_at=dispute.filed_at,
        resolved_at=packet.respond_by + timedelta(days=float(days)),
        represented=represented,
        won=would_win if represented else None,
        would_win=would_win,
        win_probability=probability,
    )
