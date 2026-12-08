"""Pre-billing intervention policy: charge, remind, step-up or skip each renewal.

``run_intervention(matrix, dataset, categories)`` trains the scorer, fits the policy on the
training window and evaluates it on test-window renewals against synthetic counterfactual
outcomes. See ``docs/intervention.md``.
"""

from chargeback_prediction.intervention.effects import (
    ACTIONS,
    DEFAULT_SCENARIOS,
    DISPUTE_DRIVERS,
    Action,
    ActionResponse,
    Driver,
    LossKind,
    ResponseModel,
    Scenario,
    default_beliefs,
    default_world,
    driver_of,
    loss_cost,
)
from chargeback_prediction.intervention.policy import (
    CategoryMix,
    Segment,
    block_rule_actions,
    cheapest,
    expected_costs,
)
from chargeback_prediction.intervention.run import (
    SCORE_BANDS,
    ActionShares,
    DriverRow,
    InterventionConfig,
    InterventionReport,
    PolicyName,
    PolicyResult,
    PricePointRow,
    ScenarioRow,
    action_shares_by_score,
    run_intervention,
)
from chargeback_prediction.intervention.simulate import (
    OUTCOMES,
    Outcome,
    Realised,
    RenewalTruth,
    realise,
)

__all__ = [
    "ACTIONS",
    "DEFAULT_SCENARIOS",
    "DISPUTE_DRIVERS",
    "OUTCOMES",
    "SCORE_BANDS",
    "Action",
    "ActionResponse",
    "ActionShares",
    "CategoryMix",
    "Driver",
    "DriverRow",
    "InterventionConfig",
    "InterventionReport",
    "LossKind",
    "Outcome",
    "PolicyName",
    "PolicyResult",
    "PricePointRow",
    "Realised",
    "RenewalTruth",
    "ResponseModel",
    "Scenario",
    "ScenarioRow",
    "Segment",
    "action_shares_by_score",
    "block_rule_actions",
    "cheapest",
    "default_beliefs",
    "default_world",
    "driver_of",
    "expected_costs",
    "loss_cost",
    "realise",
    "run_intervention",
]
