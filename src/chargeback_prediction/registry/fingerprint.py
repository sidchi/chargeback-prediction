"""Feature-spec fingerprint: which input contract a model artifact was trained against.

A scikit-learn model is a function of column *position*. Swap two features, add one in the
middle, or change what one of them means, and an old artifact keeps returning numbers, just
wrong ones. Every registered model records the fingerprint of the feature catalog it was
trained with, and the registry refuses to load it under a different one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from chargeback_prediction.features import FEATURE_SPEC_VERSION, FEATURES, FeatureSpec

FINGERPRINT_LENGTH = 16


def feature_fingerprint(
    features: Sequence[FeatureSpec] = FEATURES, *, spec_version: int = FEATURE_SPEC_VERSION
) -> str:
    """Stable hash of the ordered feature names and kinds plus the declared spec version.

    Descriptions and groups are documentation, so editing them does not invalidate models.
    Order, names, kinds and :data:`~chargeback_prediction.features.FEATURE_SPEC_VERSION` do.
    """
    canonical = json.dumps(
        {"spec_version": spec_version, "features": [[f.name, f.kind.value] for f in features]},
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]
