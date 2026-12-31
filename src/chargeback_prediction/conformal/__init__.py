"""Conformal prediction sets: dispute-recall guarantees on top of the risk score."""

from chargeback_prediction.conformal.calibration import ConformalCalibration, calibrate_model
from chargeback_prediction.conformal.predictor import (
    Band,
    ConformalPredictor,
    PredictionSets,
    conformal_quantile,
)
from chargeback_prediction.conformal.run import (
    ConformalConfig,
    ConformalReport,
    run_conformal,
)
from chargeback_prediction.conformal.split import ConformalSplit, conformal_split
from chargeback_prediction.conformal.stats import wilson_interval
from chargeback_prediction.conformal.triage import ReviewDesk, review_queue_row_costs

__all__ = [
    "Band",
    "ConformalCalibration",
    "ConformalConfig",
    "ConformalPredictor",
    "ConformalReport",
    "ConformalSplit",
    "PredictionSets",
    "ReviewDesk",
    "calibrate_model",
    "conformal_quantile",
    "conformal_split",
    "review_queue_row_costs",
    "run_conformal",
    "wilson_interval",
]
