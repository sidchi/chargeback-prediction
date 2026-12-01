"""Benchmark on the public Kaggle "Predict Chargeback Frauds" dataset (``cbp benchmark``).

The dataset is downloaded by the user, never committed; see :mod:`.kaggle`.
"""

from chargeback_prediction.benchmark.features import (
    BEHAVIOUR_FEATURES,
    BIN_RISK_FEATURE,
    BehaviourMatrix,
    BinRisk,
    build_behaviour_features,
    fit_bin_risk,
)
from chargeback_prediction.benchmark.kaggle import (
    CardTransaction,
    DatasetFormatError,
    load_transactions,
    parse_transactions,
)
from chargeback_prediction.benchmark.report import render_report, write_artifacts
from chargeback_prediction.benchmark.run import (
    FEATURE_NAMES,
    BenchmarkConfig,
    BenchmarkReport,
    run_benchmark,
)

__all__ = [
    "BEHAVIOUR_FEATURES",
    "BIN_RISK_FEATURE",
    "FEATURE_NAMES",
    "BehaviourMatrix",
    "BenchmarkConfig",
    "BenchmarkReport",
    "BinRisk",
    "CardTransaction",
    "DatasetFormatError",
    "build_behaviour_features",
    "fit_bin_risk",
    "load_transactions",
    "parse_transactions",
    "render_report",
    "run_benchmark",
    "write_artifacts",
]
