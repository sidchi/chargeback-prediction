"""Model registry, champion/challenger promotion gate and shadow scoring.

See ``docs/registry.md`` for the workflow and the reasoning behind each check.
"""

from chargeback_prediction.registry.fingerprint import feature_fingerprint
from chargeback_prediction.registry.gate import (
    GateConfig,
    GateDecision,
    GateResult,
    ModelSide,
    evaluate_promotion,
    gate_window,
)
from chargeback_prediction.registry.shadow import (
    JsonlShadowSink,
    MemoryShadowSink,
    ShadowRecord,
    ShadowSink,
    ShadowSummary,
    read_shadow_log,
    summarize_shadow,
)
from chargeback_prediction.registry.store import (
    CHALLENGER,
    CHAMPION,
    FeatureSpecMismatchError,
    IntegrityError,
    ModelRegistry,
    ModelVersion,
    RegistryError,
    TrainingWindow,
    sha256_file,
)

__all__ = [
    "CHALLENGER",
    "CHAMPION",
    "FeatureSpecMismatchError",
    "GateConfig",
    "GateDecision",
    "GateResult",
    "IntegrityError",
    "JsonlShadowSink",
    "MemoryShadowSink",
    "ModelRegistry",
    "ModelSide",
    "ModelVersion",
    "RegistryError",
    "ShadowRecord",
    "ShadowSink",
    "ShadowSummary",
    "TrainingWindow",
    "evaluate_promotion",
    "feature_fingerprint",
    "gate_window",
    "read_shadow_log",
    "sha256_file",
    "summarize_shadow",
]
