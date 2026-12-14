"""Win-rate features: what a response packet says about the case, as a numeric row.

Everything here is known **when the packet is assembled**, before the merchant decides whether to
fight. That excludes the ground-truth friendly-fraud label and, deliberately, whether the analyst
will end up attaching the externally held exhibits: the model has to price the decision *before*
that effort is spent, so it sees ``attach`` as a status and learns the average payoff of
promising evidence.

The layout is fixed by the reason-code catalog and :class:`ExhibitKind`, not by the training
data, so a model's feature order never depends on which codes happened to appear in a sample.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from chargeback_prediction.reason_codes import all_reason_codes
from chargeback_prediction.representment.packet import ExhibitStatus, Readiness, ResponsePacket
from chargeback_prediction.representment.requirements import ExhibitKind

FloatArray = npt.NDArray[np.float64]

_REASON_KEYS = tuple(rc.key for rc in all_reason_codes())
_STATUSES = tuple(ExhibitStatus)
_KINDS = tuple(ExhibitKind)

FEATURE_NAMES: tuple[str, ...] = (
    *(f"reason[{key}]" for key in _REASON_KEYS),
    "log_amount_usd",
    "adverse_facts",
    *(f"readiness[{r}]" for r in Readiness),
    "required_found_share",
    "required_open",
    *(f"{kind}[{status}]" for kind in _KINDS for status in _STATUSES),
)
"""Column order of every matrix this module builds."""


def featurize(packet: ResponsePacket) -> FloatArray:
    """The feature row for one packet, in :data:`FEATURE_NAMES` order."""
    row: dict[str, float] = {}
    key = packet.reason.key
    if key in _REASON_KEYS:
        row[f"reason[{key}]"] = 1.0
    row["log_amount_usd"] = math.log1p(max(packet.amount_cents, 0) / 100.0)
    row["adverse_facts"] = float(len(packet.adverse))
    row[f"readiness[{packet.readiness}]"] = 1.0

    required = [e for e in packet.exhibits if e.required]
    found = sum(e.status is ExhibitStatus.FOUND for e in required)
    row["required_found_share"] = found / len(required) if required else 0.0
    row["required_open"] = float(
        sum(e.status in (ExhibitStatus.WEAK, ExhibitStatus.MISSING) for e in required)
    )
    for e in packet.exhibits:
        row[f"{e.kind}[{e.status}]"] = 1.0
    return np.array([row.get(name, 0.0) for name in FEATURE_NAMES], dtype=np.float64)


def feature_matrix(packets: Sequence[ResponsePacket]) -> FloatArray:
    """Stack :func:`featurize` rows; an empty input gives a ``(0, n_features)`` matrix."""
    if not packets:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack([featurize(p) for p in packets])
