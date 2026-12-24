"""Scoring-latency benchmark with a budget that fails CI when it is exceeded."""

from chargeback_prediction.perf.benchmark import (
    Budget,
    BudgetError,
    Case,
    FeatureTiming,
    LatencyBudget,
    LatencyStats,
    PerfConfig,
    PerfReport,
    RatioBudget,
    Violation,
    check_budget,
    load_budget,
    run_perf,
)
from chargeback_prediction.perf.report import render_markdown, write_artifacts

__all__ = [
    "Budget",
    "BudgetError",
    "Case",
    "FeatureTiming",
    "LatencyBudget",
    "LatencyStats",
    "PerfConfig",
    "PerfReport",
    "RatioBudget",
    "Violation",
    "check_budget",
    "load_budget",
    "render_markdown",
    "run_perf",
    "write_artifacts",
]
