"""Walk-forward backtest: rolling-origin retraining and a data-backed retraining cadence.

``walk_forward(matrix, config)`` replays history as a sequence of training dates, each seeing
only the labels that had arrived by then, and prices every retraining cadence with the cost
model used by ``cbp evaluate``.
"""

from chargeback_prediction.backtest.walk_forward import (
    DEFAULT_CADENCES,
    BacktestConfig,
    BacktestReport,
    BreakEven,
    Cadence,
    CadenceResult,
    ServedWindow,
    TestWindow,
    cadence_label,
    walk_forward,
)

__all__ = [
    "DEFAULT_CADENCES",
    "BacktestConfig",
    "BacktestReport",
    "BreakEven",
    "Cadence",
    "CadenceResult",
    "ServedWindow",
    "TestWindow",
    "cadence_label",
    "walk_forward",
]
