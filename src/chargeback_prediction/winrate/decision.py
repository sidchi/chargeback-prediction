"""Fight or accept: the expected-recovery rule, and the policies it is compared with.

When a charge is disputed the network debits the merchant immediately. The merchant then either
**accepts** (the debit stands) or **fights** by submitting a response packet::

    accept:  net = 0                                (the dispute fee is paid either way)
    fight:   net = P(win) · recovery · amount − fight cost
             where fight cost = analyst time on the packet + any per-representment fee

The network chargeback fee is charged whether the merchant wins or loses, so it is the same in
both branches and drops out of the decision (it is in :class:`~chargeback_prediction.evaluation.
costs.CostModel` for the *prevention* side). A merchant should therefore fight exactly when::

    P(win) > fight cost / (recovery · amount)

The threshold depends on the amount, which is why a flat "fight everything over $X" rule is
wrong in both directions: a $9 dispute needs a near-certain win, a $300 one only a long shot.

All dollar figures are illustrative defaults for a digital subscription merchant, not benchmarks.
Arbitration escalation, pre-arbitration and issuer response windows are out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class Action(StrEnum):
    FIGHT = "fight"
    ACCEPT = "accept"


@dataclass(frozen=True, slots=True)
class RepresentmentEconomics:
    """What it costs to fight, and what a win returns."""

    packet_ops_cost_usd: float = 12.0
    """Analyst time to review the assembled packet, attach the external exhibits and submit."""
    representment_fee_usd: float = 10.0
    """Per-representment fee charged by some acquirers (zero for others)."""
    recovery_share: float = 1.0
    """Share of the disputed amount returned on a win (processing fees are not always refunded)."""

    def __post_init__(self) -> None:
        if self.packet_ops_cost_usd < 0 or self.representment_fee_usd < 0:
            raise ValueError("costs must be >= 0")
        if not 0.0 < self.recovery_share <= 1.0:
            raise ValueError("recovery_share must be in (0, 1]")

    @property
    def fight_cost_usd(self) -> float:
        return self.packet_ops_cost_usd + self.representment_fee_usd

    def recovery_usd(self, amount_usd: npt.ArrayLike) -> FloatArray:
        return np.asarray(amount_usd, dtype=np.float64) * self.recovery_share

    def break_even(self, amount_usd: npt.ArrayLike) -> FloatArray:
        """Win probability above which fighting beats accepting, per amount.

        Above 1 means no win probability makes the fight worth it (the dispute is too small).
        """
        recovery = self.recovery_usd(amount_usd)
        with np.errstate(divide="ignore"):
            return np.asarray(
                np.where(recovery > 0, self.fight_cost_usd / recovery, np.inf), dtype=np.float64
            )

    def expected_net(self, p_win: npt.ArrayLike, amount_usd: npt.ArrayLike) -> FloatArray:
        """Expected dollars from fighting, relative to accepting."""
        p = np.asarray(p_win, dtype=np.float64)
        return np.asarray(p * self.recovery_usd(amount_usd) - self.fight_cost_usd, np.float64)

    def realised_net(self, won: npt.ArrayLike, amount_usd: npt.ArrayLike) -> FloatArray:
        """Dollars from fighting once the ruling is known, relative to accepting."""
        w = np.asarray(won, dtype=np.float64)
        return np.asarray(w * self.recovery_usd(amount_usd) - self.fight_cost_usd, np.float64)


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    win_probability: float
    break_even: float
    expected_net_usd: float
    """Of fighting, relative to accepting. Positive exactly when the action is FIGHT."""

    def explain(self) -> str:
        verb = "fight" if self.action is Action.FIGHT else "accept"
        return (
            f"{verb}: P(win) {self.win_probability:.0%} vs break-even {self.break_even:.0%}; "
            f"fighting is worth {self.expected_net_usd:+,.2f} USD in expectation"
        )


def decide(
    p_win: float, amount_cents: int, economics: RepresentmentEconomics | None = None
) -> Decision:
    """The fight/accept call for one dispute.

    Raises:
        ValueError: for a probability outside [0, 1] or a non-positive amount.
    """
    if not 0.0 <= p_win <= 1.0:
        raise ValueError("p_win must be in [0, 1]")
    if amount_cents <= 0:
        raise ValueError("amount_cents must be positive")
    econ = economics or RepresentmentEconomics()
    amount = amount_cents / 100.0
    net = float(econ.expected_net(p_win, amount))
    return Decision(
        Action.FIGHT if net > 0 else Action.ACCEPT,
        p_win,
        float(econ.break_even(amount)),
        net,
    )


def fight_mask(
    p_win: npt.ArrayLike, amount_usd: npt.ArrayLike, economics: RepresentmentEconomics
) -> BoolArray:
    """Vectorised :func:`decide`: True where fighting has positive expected value."""
    return np.asarray(economics.expected_net(p_win, amount_usd) > 0.0, dtype=np.bool_)


class Policy(StrEnum):
    ACCEPT_ALL = "accept_all"
    FIGHT_ALL = "fight_all"
    FIGHT_UNLESS_ADVERSE = "fight_unless_adverse"
    REASON_CODE_RATE = "reason_code_rate"
    MODEL = "model"
    HINDSIGHT = "hindsight"

    @property
    def label(self) -> str:
        return _LABELS[self]


_LABELS = {
    Policy.ACCEPT_ALL: "Accept every dispute",
    Policy.FIGHT_ALL: "Fight every dispute",
    Policy.FIGHT_UNLESS_ADVERSE: "Fight unless the packet has an adverse fact",
    Policy.REASON_CODE_RATE: "Expected value from the reason-code win rate",
    Policy.MODEL: "Expected value from the win-rate model",
    Policy.HINDSIGHT: "Perfect foresight (upper bound)",
}


@dataclass(frozen=True, slots=True)
class PolicyResult:
    policy: Policy
    fights: BoolArray
    """Per dispute: did the policy fight?"""
    net_usd: FloatArray
    """Per dispute: realised dollars relative to accepting everything."""

    @property
    def fight_share(self) -> float:
        return float(self.fights.mean()) if self.fights.size else 0.0

    @property
    def total_usd(self) -> float:
        return float(self.net_usd.sum())


def evaluate_policy(
    policy: Policy,
    fights: BoolArray,
    would_win: npt.ArrayLike,
    amount_usd: npt.ArrayLike,
    economics: RepresentmentEconomics,
) -> PolicyResult:
    """Realised value of a fight/accept vector against the potential outcomes."""
    f = np.asarray(fights, dtype=np.bool_)
    net = np.where(f, economics.realised_net(would_win, amount_usd), 0.0)
    return PolicyResult(policy, f, np.asarray(net, dtype=np.float64))


def hindsight_fights(
    would_win: npt.ArrayLike, amount_usd: npt.ArrayLike, economics: RepresentmentEconomics
) -> BoolArray:
    """Fight exactly the disputes that would be won, if winning pays more than the fight costs."""
    w = np.asarray(would_win, dtype=np.bool_)
    return np.asarray(w & (economics.realised_net(w, amount_usd) > 0.0), dtype=np.bool_)
