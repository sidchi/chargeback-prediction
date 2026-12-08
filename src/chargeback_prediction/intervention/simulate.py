"""Synthetic counterfactual outcomes: what each renewal would have cost under each action.

Offline evaluation of an intervention policy has a missing-data problem: history records what
happened when every renewal was *charged*, never what a reminder or a 3DS challenge would have
done. The synthetic data can fill that gap because it knows each customer's hidden
:class:`~chargeback_prediction.intervention.effects.Driver`. Given the world's response model,
every renewal gets one uniform draw ``u``:

* a would-be disputer's dispute is avoided under action ``x`` iff ``u < avoid_x[driver]``;
* a customer who would have paid is lost under ``x`` iff ``u < legit_loss_x``.

Using the same ``u`` for every action and every policy (common random numbers) makes policy
comparisons paired: two policies that take the same action on a row get the same outcome, so
their cost difference comes only from the rows where they differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from chargeback_prediction.evaluation import CostModel
from chargeback_prediction.intervention.effects import (
    ACTIONS,
    DISPUTE_DRIVERS,
    Driver,
    ResponseModel,
    driver_of,
    loss_cost,
)
from chargeback_prediction.intervention.policy import Segment
from chargeback_prediction.reason_codes import DisputeCategory
from chargeback_prediction.synthetic.generator import SyntheticDataset

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class Outcome(StrEnum):
    PAID = "paid"
    """Charged, kept, not disputed."""
    DISPUTED = "disputed"
    """Charged and disputed: full chargeback cost."""
    SHIFTED = "liability_shifted"
    """Disputed as fraud after 3DS: the issuer's loss; the merchant pays only handling."""
    AVOIDED = "dispute_avoided"
    """A would-be disputer cancelled, abandoned the challenge or was skipped."""
    LOST = "customer_lost"
    """A customer who would have paid cancelled, abandoned or was skipped."""


OUTCOMES: tuple[Outcome, ...] = tuple(Outcome)


@dataclass(frozen=True, slots=True)
class RenewalTruth:
    """Hidden ground truth for a set of charges, aligned with a feature matrix's rows."""

    drivers: tuple[Driver, ...]
    categories: tuple[DisputeCategory | None, ...]
    """The filed dispute's category; ``None`` when not disputed."""

    def __post_init__(self) -> None:
        if len(self.drivers) != len(self.categories):
            raise ValueError("drivers and categories must align")
        for d, c in zip(self.drivers, self.categories, strict=True):
            if (d is Driver.NONE) != (c is None):
                raise ValueError("a row has a category if and only if it has a dispute driver")

    def __len__(self) -> int:
        return len(self.drivers)

    @property
    def disputed(self) -> npt.NDArray[np.bool_]:
        return np.array([d is not Driver.NONE for d in self.drivers], dtype=np.bool_)

    @classmethod
    def from_dataset(
        cls, dataset: SyntheticDataset, transaction_ids: Sequence[str]
    ) -> RenewalTruth:
        """Look up each transaction's driver from the generator's hidden labels.

        Raises:
            KeyError: if a transaction id is not in the dataset.
        """
        persona = {c.customer_id: c.persona for c in dataset.customers}
        customer = {t.transaction_id: t.customer_id for t in dataset.transactions}
        disputes = {d.transaction_id: d for d in dataset.disputes}
        drivers: list[Driver] = []
        categories: list[DisputeCategory | None] = []
        for tid in transaction_ids:
            if tid not in customer:
                raise KeyError(f"transaction {tid!r} is not in the dataset")
            dispute = disputes.get(tid)
            drivers.append(
                driver_of(
                    persona[customer[tid]],
                    disputed=dispute is not None,
                    friendly_fraud=dispute is not None and dispute.is_friendly_fraud,
                )
            )
            categories.append(dispute.category if dispute else None)
        return cls(tuple(drivers), tuple(categories))

    def oracle_segments(self) -> tuple[Segment, ...]:
        """One-hot segments by (driver, category): perfect knowledge of *why* a row disputes."""
        rows = list(zip(self.drivers, self.categories, strict=True))
        out = []
        for d in DISPUTE_DRIVERS:
            for c in DisputeCategory:
                w = np.array([dd is d and cc is c for dd, cc in rows], dtype=np.float64)
                if w.any():
                    out.append(Segment(str(d), c, w))
        return tuple(out)


@dataclass(frozen=True, slots=True)
class Realised:
    """Per-row outcome and cost of one set of actions."""

    actions: IntArray
    outcomes: tuple[Outcome, ...]
    costs: FloatArray

    @property
    def total_cost(self) -> float:
        return float(self.costs.sum())

    def action_counts(self) -> Mapping[str, int]:
        counts = np.bincount(self.actions, minlength=len(ACTIONS))
        return {str(a): int(n) for a, n in zip(ACTIONS, counts, strict=True)}

    def outcome_counts(self) -> Mapping[str, int]:
        return {str(o): sum(1 for x in self.outcomes if x is o) for o in OUTCOMES}


def realise(
    world: ResponseModel,
    actions: npt.ArrayLike,
    truth: RenewalTruth,
    amounts: npt.ArrayLike,
    u: npt.ArrayLike,
    costs: CostModel,
) -> Realised:
    """Sample each row's outcome under its action and price it."""
    act = np.asarray(actions, dtype=np.int64)
    a = np.asarray(amounts, dtype=np.float64)
    draws = np.asarray(u, dtype=np.float64)
    n = len(truth)
    if act.shape != (n,) or a.shape != (n,) or draws.shape != (n,):
        raise ValueError("actions, amounts and draws need one entry per row")
    if ((act < 0) | (act >= len(ACTIONS))).any():
        raise ValueError("actions must index ACTIONS")
    chargeback = costs.chargeback_cost(a)
    out_costs = np.empty(n, dtype=np.float64)
    outcomes: list[Outcome] = []
    for i in range(n):
        r = world[ACTIONS[act[i]]]
        driver, category = truth.drivers[i], truth.categories[i]
        cost = r.fee_usd
        if driver is Driver.NONE:
            if draws[i] < r.legit_loss:
                outcome = Outcome.LOST
                cost += float(loss_cost(r.loss_kind, a[i], costs))
            else:
                outcome = Outcome.PAID
        elif draws[i] < r.avoid_rate(driver):
            outcome = Outcome.AVOIDED
        elif r.liability_shift and category is DisputeCategory.FRAUD:
            outcome = Outcome.SHIFTED
            cost += costs.ops_cost_per_dispute_usd
        else:
            outcome = Outcome.DISPUTED
            cost += float(chargeback[i])
        out_costs[i] = cost
        outcomes.append(outcome)
    return Realised(actions=act, outcomes=tuple(outcomes), costs=out_costs)
