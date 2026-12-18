"""Segment robustness: how ranking, calibration and cost hold up by slice of traffic."""

from chargeback_prediction.segments.evaluate import (
    SegmentConfig,
    SegmentReport,
    SegmentResult,
    evaluate_segments,
    segments_for_evaluation,
)
from chargeback_prediction.segments.labels import Dimension, SegmentLabels, tenure_bucket
from chargeback_prediction.segments.stats import (
    calibration_p_value,
    holm_adjust,
    poisson_binomial_pmf,
)

__all__ = [
    "Dimension",
    "SegmentConfig",
    "SegmentLabels",
    "SegmentReport",
    "SegmentResult",
    "calibration_p_value",
    "evaluate_segments",
    "holm_adjust",
    "poisson_binomial_pmf",
    "segments_for_evaluation",
    "tenure_bucket",
]
