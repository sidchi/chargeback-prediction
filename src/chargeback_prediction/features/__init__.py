"""Point-in-time feature pipeline for chargeback-risk models.

See :mod:`chargeback_prediction.features.spec` for the catalog and ``docs/features.md`` for
the rendered feature table.
"""

from chargeback_prediction.features.pipeline import (
    LABEL_COLUMNS,
    FeatureRow,
    FeatureTable,
    build_features,
)
from chargeback_prediction.features.spec import (
    FEATURE_NAMES,
    FEATURE_SPEC_VERSION,
    FEATURES,
    HISTORY_CAP_DAYS,
    FeatureGroup,
    FeatureKind,
    FeatureSpec,
    render_feature_table,
)
from chargeback_prediction.features.vectorized import (
    FeatureFrame,
    build_feature_frame,
    build_features_vectorized,
)

__all__ = [
    "FEATURES",
    "FEATURE_NAMES",
    "FEATURE_SPEC_VERSION",
    "HISTORY_CAP_DAYS",
    "LABEL_COLUMNS",
    "FeatureFrame",
    "FeatureGroup",
    "FeatureKind",
    "FeatureRow",
    "FeatureSpec",
    "FeatureTable",
    "build_feature_frame",
    "build_features",
    "build_features_vectorized",
    "render_feature_table",
]
