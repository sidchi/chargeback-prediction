"""Dispute-ratio early warning: forecast the network programmes' monthly ratios.

``forecast(History.from_dataset(dataset), as_of)`` predicts each month's dispute count and
ratio for Visa VAMP and Mastercard ECM/HECM from the scores of charges that can still be
disputed, and ``backtest`` replays it month by month. See ``docs/early-warning.md``.
"""

from chargeback_prediction.early_warning.backtest import (
    Actual,
    BacktestResult,
    Replay,
    Score,
    actual,
    backtest,
    origins,
)
from chargeback_prediction.early_warning.calendar import Month
from chargeback_prediction.early_warning.delay import DelayDistribution
from chargeback_prediction.early_warning.forecast import (
    Forecast,
    ForecastConfig,
    MonthForecast,
    Quantiles,
    Scorer,
    forecast,
    model_scorer,
)
from chargeback_prediction.early_warning.history import History, to_days
from chargeback_prediction.early_warning.programmes import (
    DEFAULT_PROGRAMMES,
    ECM,
    HECM,
    VAMP,
    Programme,
)

__all__ = [
    "DEFAULT_PROGRAMMES",
    "ECM",
    "HECM",
    "VAMP",
    "Actual",
    "BacktestResult",
    "DelayDistribution",
    "Forecast",
    "ForecastConfig",
    "History",
    "Month",
    "MonthForecast",
    "Programme",
    "Quantiles",
    "Replay",
    "Score",
    "Scorer",
    "actual",
    "backtest",
    "forecast",
    "model_scorer",
    "origins",
    "to_days",
]
