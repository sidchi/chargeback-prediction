"""Pre-billing actions and how customers respond to them.

Before a renewal is billed, a subscription merchant can do one of four things:

==========  ================================================================================
Action      What happens
==========  ================================================================================
charge      Bill as scheduled, with the usual soft-decline retry schedule. The default.
remind      Email first ("your plan renews on 12 March for $149; manage or cancel here"),
            then bill. A customer who forgot about the subscription can cancel instead of
            disputing; a happy customer occasionally cancels too.
step_up     Ask the customer to authenticate the renewal with 3-D Secure before billing.
            Someone holding a stolen card usually can't, and an authenticated charge shifts
            liability for *fraud-coded* disputes to the issuer. Off-session customers often
            don't come back to complete the challenge, so some good renewals are lost.
skip        Don't bill this cycle. No dispute is possible, but a good customer's renewal is
            lost exactly as with a false decline in ``cbp evaluate``.
==========  ================================================================================

Each action's effect is an :class:`ActionResponse`: how likely it is to stop a would-be
dispute (per *segment* of disputer), how likely it is to lose a customer who would have paid,
what that loss costs, and the action's own fee. The same type describes two different things:

* the **world** (:func:`default_world`): ground-truth responses keyed by :class:`Driver`, the
  hidden reason a customer disputes. Only the simulator sees it.
* the **planner's beliefs** (:func:`default_beliefs`): responses keyed by dispute *category*
  (fraud / consumer), which a merchant can observe on past disputes. The policy decides with
  these. They are deliberately coarser than the world, as a merchant's priors would be.

Every number here is an illustrative assumption, not a measurement. The point of the module is
the decision machinery and an honest evaluation of it; ``docs/intervention.md`` explains how to
replace the assumptions with measured effects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation import CostModel
from chargeback_prediction.reason_codes import DisputeCategory
from chargeback_prediction.synthetic.schema import Persona

FloatArray = npt.NDArray[np.float64]


class Action(StrEnum):
    CHARGE = "charge"
    REMIND = "remind"
    STEP_UP = "step_up"
    SKIP = "skip"

    @property
    def label(self) -> str:
        return _ACTION_LABELS[self]


_ACTION_LABELS = {
    Action.CHARGE: "Charge as scheduled",
    Action.REMIND: "Reminder email, then charge",
    Action.STEP_UP: "Step-up (3DS), then charge",
    Action.SKIP: "Skip this cycle",
}

ACTIONS: tuple[Action, ...] = tuple(Action)
"""Column order of every cost matrix. Ties go to the earlier action, so ``charge`` wins a tie."""


class Driver(StrEnum):
    """Why a customer would dispute this renewal: hidden ground truth from the generator."""

    NONE = "none"
    """Would not dispute."""
    FORGOTTEN = "forgotten"
    """Stopped using the product, kept paying, disputes the renewal (friendly fraud)."""
    BILLED_AFTER_CANCEL = "billed_after_cancel"
    """Cancelled, was billed anyway, disputes it: the merchant's fault (a legitimate 13.2)."""
    SERIAL = "serial"
    """Habitual disputer claiming fraud on their own charge (friendly fraud)."""
    STOLEN_CARD = "stolen_card"
    """A fraudster's subscription on a stolen card; the real cardholder disputes (true fraud)."""
    SERVICE = "service"
    """A genuine complaint from an otherwise good customer."""


DISPUTE_DRIVERS: tuple[Driver, ...] = tuple(d for d in Driver if d is not Driver.NONE)


def driver_of(persona: Persona, *, disputed: bool, friendly_fraud: bool) -> Driver:
    """Map the generator's hidden labels on one charge to its :class:`Driver`."""
    if not disputed:
        return Driver.NONE
    if persona is Persona.FORGETFUL:
        return Driver.FORGOTTEN if friendly_fraud else Driver.BILLED_AFTER_CANCEL
    return {
        Persona.SERIAL_DISPUTER: Driver.SERIAL,
        Persona.FRAUDSTER: Driver.STOLEN_CARD,
        Persona.GOOD: Driver.SERVICE,
    }[persona]


class LossKind(StrEnum):
    """What it costs when an action loses a customer who would have paid."""

    DECLINE = "decline"
    """The renewal isn't collected: the false-decline cost (lost margin plus churn risk)."""
    CANCEL = "cancel"
    """The customer cancels: lost margin plus their whole future value."""


def loss_cost(kind: LossKind, amounts: npt.ArrayLike, costs: CostModel) -> FloatArray:
    a = np.asarray(amounts, dtype=np.float64)
    if kind is LossKind.DECLINE:
        return costs.false_decline_cost(a)
    return np.asarray(a * costs.gross_margin + costs.customer_lifetime_value_usd, np.float64)


def _probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True, slots=True)
class ActionResponse:
    """How customers respond to one action."""

    avoid: Mapping[str, float]
    """P(a would-be dispute doesn't happen | the disputer's segment): they cancel instead,
    or never complete the challenge. Keys are :class:`Driver` or category values."""
    legit_loss: float
    """P(a customer who would have paid without disputing is lost)."""
    loss_kind: LossKind
    fee_usd: float
    """Cost of taking the action at all (email send, 3DS fee and support, a review slot)."""
    liability_shift: bool = False
    """Fraud-coded disputes on a charge that went through become the issuer's loss; the
    merchant still handles the case (``ops_cost_per_dispute_usd``)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "avoid", MappingProxyType(dict(self.avoid)))
        for key, value in self.avoid.items():
            _probability(f"avoid[{key!r}]", value)
        _probability("legit_loss", self.legit_loss)
        if self.fee_usd < 0:
            raise ValueError("fee_usd must be >= 0")

    def avoid_rate(self, key: str) -> float:
        try:
            return self.avoid[key]
        except KeyError:
            raise KeyError(f"no avoid rate for segment {key!r}") from None

    def scaled(self, *, avoid: float = 1.0, legit_loss: float = 1.0) -> ActionResponse:
        """Copy with every avoid rate and the legit-loss rate multiplied (capped at 1)."""
        if avoid < 0 or legit_loss < 0:
            raise ValueError("multipliers must be >= 0")
        return replace(
            self,
            avoid={k: min(1.0, v * avoid) for k, v in self.avoid.items()},
            legit_loss=min(1.0, self.legit_loss * legit_loss),
        )


@dataclass(frozen=True, slots=True)
class ResponseModel:
    """One :class:`ActionResponse` per action, over a fixed set of segment keys."""

    responses: Mapping[Action, ActionResponse]
    keys: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        missing = [a for a in ACTIONS if a not in self.responses]
        if missing:
            raise ValueError(f"no response for actions {[str(a) for a in missing]}")
        object.__setattr__(self, "responses", MappingProxyType(dict(self.responses)))
        for action, r in self.responses.items():
            gaps = [k for k in self.keys if k not in r.avoid]
            if gaps:
                raise ValueError(f"{action}: no avoid rate for segments {gaps}")

    def __getitem__(self, action: Action) -> ActionResponse:
        return self.responses[action]

    def replace(self, action: Action, response: ActionResponse) -> ResponseModel:
        return ResponseModel({**self.responses, action: response}, self.keys)


def _uniform(keys: tuple[str, ...], value: float) -> dict[str, float]:
    return dict.fromkeys(keys, value)


_DRIVER_KEYS = tuple(str(d) for d in DISPUTE_DRIVERS)
_CATEGORY_KEYS = tuple(str(c) for c in DisputeCategory)

REMIND_FEE_USD = 0.02
STEP_UP_FEE_USD = 0.15


def default_world(costs: CostModel | None = None) -> ResponseModel:
    """Ground-truth responses used to simulate counterfactual outcomes (illustrative)."""
    c = costs or CostModel()
    return ResponseModel(
        {
            Action.CHARGE: ActionResponse(_uniform(_DRIVER_KEYS, 0.0), 0.0, LossKind.DECLINE, 0.0),
            Action.REMIND: ActionResponse(
                {
                    Driver.FORGOTTEN: 0.55,  # reminded they still pay, most cancel instead
                    Driver.BILLED_AFTER_CANCEL: 0.90,  # "I cancelled!" reaches support first
                    Driver.SERIAL: 0.05,
                    Driver.STOLEN_CARD: 0.0,  # the email goes to the fraudster
                    Driver.SERVICE: 0.20,
                },
                legit_loss=0.01,
                loss_kind=LossKind.CANCEL,
                fee_usd=REMIND_FEE_USD,
            ),
            Action.STEP_UP: ActionResponse(
                {
                    Driver.FORGOTTEN: 0.60,  # not engaged enough to complete a challenge
                    Driver.BILLED_AFTER_CANCEL: 0.95,
                    Driver.SERIAL: 0.10,
                    Driver.STOLEN_CARD: 0.90,  # can't pass the issuer's authentication
                    Driver.SERVICE: 0.10,
                },
                legit_loss=0.15,
                loss_kind=LossKind.DECLINE,
                fee_usd=STEP_UP_FEE_USD,
                liability_shift=True,
            ),
            Action.SKIP: ActionResponse(
                _uniform(_DRIVER_KEYS, 1.0), 1.0, LossKind.DECLINE, c.action_cost_usd
            ),
        },
        keys=_DRIVER_KEYS,
    )


def default_beliefs(costs: CostModel | None = None) -> ResponseModel:
    """The planner's priors, keyed by observable dispute category (illustrative round numbers).

    Same fees and loss rates as the world; avoid rates are a merchant's guesses per category,
    because the driver behind a dispute is not observable.
    """
    c = costs or CostModel()
    return ResponseModel(
        {
            Action.CHARGE: ActionResponse(
                _uniform(_CATEGORY_KEYS, 0.0), 0.0, LossKind.DECLINE, 0.0
            ),
            Action.REMIND: ActionResponse(
                {
                    DisputeCategory.FRAUD: 0.10,
                    DisputeCategory.CONSUMER: 0.50,
                    DisputeCategory.PROCESSING: 0.50,
                },
                legit_loss=0.01,
                loss_kind=LossKind.CANCEL,
                fee_usd=REMIND_FEE_USD,
            ),
            Action.STEP_UP: ActionResponse(
                _uniform(_CATEGORY_KEYS, 0.50),
                legit_loss=0.15,
                loss_kind=LossKind.DECLINE,
                fee_usd=STEP_UP_FEE_USD,
                liability_shift=True,
            ),
            Action.SKIP: ActionResponse(
                _uniform(_CATEGORY_KEYS, 1.0), 1.0, LossKind.DECLINE, c.action_cost_usd
            ),
        },
        keys=_CATEGORY_KEYS,
    )


@dataclass(frozen=True, slots=True)
class Scenario:
    """A named perturbation of the world, for checking how robust a fixed policy is."""

    name: str
    remind_avoid: float = 1.0
    remind_legit_loss: float = 1.0
    step_up_avoid: float = 1.0
    step_up_legit_loss: float = 1.0

    def apply(self, world: ResponseModel) -> ResponseModel:
        return world.replace(
            Action.REMIND,
            world[Action.REMIND].scaled(avoid=self.remind_avoid, legit_loss=self.remind_legit_loss),
        ).replace(
            Action.STEP_UP,
            world[Action.STEP_UP].scaled(
                avoid=self.step_up_avoid, legit_loss=self.step_up_legit_loss
            ),
        )


DEFAULT_SCENARIOS: tuple[Scenario, ...] = (
    Scenario("as assumed"),
    Scenario("reminders half as effective", remind_avoid=0.5),
    Scenario("reminder cancellations ×3", remind_legit_loss=3.0),
    Scenario("step-up abandonment ×2", step_up_legit_loss=2.0),
    Scenario("step-up abandonment ×0.5", step_up_legit_loss=0.5),
    Scenario("everything half as effective", remind_avoid=0.5, step_up_avoid=0.5),
)
