"""Representment win-rate model: should the merchant fight this dispute?

``simulate_outcomes`` adds synthetic issuer rulings to a dataset's disputes, ``WinRateModel``
predicts the chance of winning from the evidence in the response packet, ``decide`` turns that
into fight-or-accept by expected recovery net of fees, and ``run_winrate`` prices the policy
against alternatives. See ``docs/winrate.md``.
"""

from chargeback_prediction.winrate.decision import (
    Action,
    Decision,
    Policy,
    RepresentmentEconomics,
    decide,
    fight_mask,
)
from chargeback_prediction.winrate.features import FEATURE_NAMES, feature_matrix, featurize
from chargeback_prediction.winrate.model import (
    ReasonCodeBaseline,
    Split,
    WinRateModel,
    time_split,
)
from chargeback_prediction.winrate.outcomes import (
    OutcomeConfig,
    RepresentmentOutcome,
    simulate_outcomes,
)
from chargeback_prediction.winrate.run import WinRateConfig, WinRateReport, evaluate, run_winrate

__all__ = [
    "FEATURE_NAMES",
    "Action",
    "Decision",
    "OutcomeConfig",
    "Policy",
    "ReasonCodeBaseline",
    "RepresentmentEconomics",
    "RepresentmentOutcome",
    "Split",
    "WinRateConfig",
    "WinRateModel",
    "WinRateReport",
    "decide",
    "evaluate",
    "feature_matrix",
    "featurize",
    "fight_mask",
    "run_winrate",
    "simulate_outcomes",
    "time_split",
]
