"""Validate and assemble the feature matrix for ``POST /v1/score:batch``.

Framework-free so it can be tested and reused from a batch job. The rules are exactly those
of :class:`~chargeback_prediction.service.schemas.TransactionFeatures` (which ``/v1/score``
enforces field by field through pydantic), applied to the whole matrix at once: one numpy pass
per feature kind instead of one Python object per row.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from chargeback_prediction.features import FEATURES, FeatureKind

FloatArray = npt.NDArray[np.float64]

MAX_REPORTED = 10
"""Problems listed in an error message; a bad batch usually has the same fault in every row."""

_KIND = {f.name: f.kind for f in FEATURES}


class BatchValidationError(ValueError):
    """The request is well-formed JSON but not a valid feature table."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = tuple(problems)


def feature_matrix(
    columns: Sequence[str],
    rows: Sequence[Sequence[float]],
    transaction_ids: Sequence[str],
    feature_names: Sequence[str],
) -> FloatArray:
    """The ``(n_rows, n_features)`` matrix in the model's column order.

    Raises:
        BatchValidationError: for missing, unknown or repeated columns, and for values that
            ``TransactionFeatures`` would reject (non-finite, negative, a flag that is not
            0/1, a count that is not an integer).
    """
    _check_columns(columns, feature_names)
    position = {name: i for i, name in enumerate(columns)}
    order = [position[name] for name in feature_names]
    X: FloatArray = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(columns))[:, order]

    bad = ~np.isfinite(X)
    rules: list[str] = []
    for j, name in enumerate(feature_names):
        column = X[:, j]
        kind = _KIND.get(name, FeatureKind.NUMERIC)
        with np.errstate(invalid="ignore"):  # NaN comparisons are already flagged as non-finite
            if kind is FeatureKind.FLAG:
                bad[:, j] |= (column != 0.0) & (column != 1.0)
                rules.append("must be 0 or 1")
            elif kind is FeatureKind.COUNT:
                bad[:, j] |= (column < 0.0) | (column != np.floor(column))
                rules.append("must be a non-negative integer")
            else:
                bad[:, j] |= column < 0.0
                rules.append("must be non-negative")

    if bad.any():
        offenders = np.argwhere(bad)
        problems = [
            f"{transaction_ids[i]} (rows[{i}]): {feature_names[j]}={X[i, j]!r} "
            f"{'must be a finite number' if not np.isfinite(X[i, j]) else rules[j]}"
            for i, j in offenders[:MAX_REPORTED]
        ]
        if len(offenders) > MAX_REPORTED:
            problems.append(f"... and {len(offenders) - MAX_REPORTED} more invalid values")
        raise BatchValidationError(problems)
    return X


def _check_columns(columns: Sequence[str], feature_names: Sequence[str]) -> None:
    repeated = sorted(name for name, n in Counter(columns).items() if n > 1)
    missing = sorted(set(feature_names) - set(columns))
    unknown = sorted(set(columns) - set(feature_names))
    problems = []
    if repeated:
        problems.append(f"repeated columns: {', '.join(repeated)}")
    if missing:
        problems.append(f"missing columns: {', '.join(missing)}")
    if unknown:
        problems.append(f"unknown columns: {', '.join(unknown)}")
    if problems:
        raise BatchValidationError(problems)
