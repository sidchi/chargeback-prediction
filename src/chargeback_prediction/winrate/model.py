"""The win-rate model, its reason-code baseline, and the time split they are trained on.

Training rows are disputes the merchant **fought** and whose ruling had arrived before the test
window began: a dispute filed before the cutoff but decided after it is not yet a label at the
cutoff, and using it would let the model see the future (the same label-gap rule as
:mod:`chargeback_prediction.modeling.split`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from chargeback_prediction.modeling.models import Classifier, ModelKind, build_model, predict_risk
from chargeback_prediction.representment.packet import ResponsePacket
from chargeback_prediction.winrate.features import FEATURE_NAMES, feature_matrix
from chargeback_prediction.winrate.outcomes import RepresentmentOutcome

FloatArray = npt.NDArray[np.float64]

MIN_TRAINING_ROWS = 50
MIN_PER_CLASS = 5


@dataclass(frozen=True, slots=True)
class Split:
    """Indices into the packet list, by role."""

    cutoff: datetime
    train: tuple[int, ...]
    """Fought disputes decided before the cutoff."""
    test: tuple[int, ...]
    """Every dispute filed at or after the cutoff, fought or not."""
    dropped_unresolved: int
    """Fought before the cutoff but not yet decided at it: not usable as labels."""


def time_split(
    packets: Sequence[ResponsePacket],
    outcomes: Mapping[str, RepresentmentOutcome],
    *,
    test_fraction: float = 0.3,
) -> Split:
    """Split by filing time: the earliest ``1 − test_fraction`` of disputes train, the rest test.

    Raises:
        ValueError: for a fraction outside (0, 1), an empty packet list, or a packet with no
            outcome.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    if not packets:
        raise ValueError("need at least one packet")
    try:
        rows = [outcomes[p.dispute_id] for p in packets]
    except KeyError as exc:
        raise ValueError(f"no outcome for dispute {exc.args[0]!r}") from None
    order = sorted(range(len(rows)), key=lambda i: (rows[i].filed_at, rows[i].dispute_id))
    if len(order) < 2:
        raise ValueError("need at least two packets to split")
    first_test = min(max(round(len(order) * (1.0 - test_fraction)), 1), len(order) - 1)
    cutoff = rows[order[first_test]].filed_at
    train: list[int] = []
    test: list[int] = []
    unresolved = 0
    for i in order:
        r = rows[i]
        if r.filed_at >= cutoff:
            test.append(i)
        elif not r.represented:
            continue
        elif r.resolved_at < cutoff:
            train.append(i)
        else:
            unresolved += 1
    return Split(cutoff, tuple(train), tuple(test), unresolved)


def _labels(rows: Sequence[RepresentmentOutcome]) -> npt.NDArray[np.bool_]:
    if any(r.won is None for r in rows):
        raise ValueError("training rows must all have been represented")
    return np.array([bool(r.won) for r in rows], dtype=np.bool_)


def _check_training(y: npt.NDArray[np.bool_]) -> None:
    if y.size < MIN_TRAINING_ROWS:
        raise ValueError(
            f"need at least {MIN_TRAINING_ROWS} resolved representments to fit a win-rate "
            f"model, have {y.size}; generate more customers or a longer history"
        )
    if min(int(y.sum()), int((~y).sum())) < MIN_PER_CLASS:
        raise ValueError(f"need at least {MIN_PER_CLASS} wins and {MIN_PER_CLASS} losses to fit")


class WinRateModel:
    """P(win) for a response packet, from the evidence it holds.

    Wraps one of the project's baseline classifiers. The probabilities are left un-reweighted so
    they can be multiplied by a dollar amount: the fight/accept rule is only as good as their
    calibration.
    """

    def __init__(self, kind: ModelKind = ModelKind.LOGREG, *, seed: int = 0) -> None:
        self.kind = kind
        self._seed = seed
        self._clf: Classifier | None = None
        self.training_rows = 0

    @property
    def fitted(self) -> bool:
        return self._clf is not None

    def fit(
        self, packets: Sequence[ResponsePacket], outcomes: Sequence[RepresentmentOutcome]
    ) -> WinRateModel:
        """Fit on represented disputes. Raises ``ValueError`` if too few or one-sided."""
        if len(packets) != len(outcomes):
            raise ValueError("packets and outcomes must be the same length")
        y = _labels(outcomes)
        _check_training(y)
        clf = build_model(self.kind, seed=self._seed)
        clf.fit(feature_matrix(packets), y)
        self._clf = clf
        self.training_rows = int(y.size)
        return self

    def predict(self, packets: Sequence[ResponsePacket]) -> FloatArray:
        """Win probability for each packet."""
        if self._clf is None:
            raise RuntimeError("model is not fitted")
        if not packets:
            return np.empty(0, dtype=np.float64)
        return predict_risk(self._clf, feature_matrix(packets))

    def predict_one(self, packet: ResponsePacket) -> float:
        return float(self.predict([packet])[0])

    def coefficients(self) -> dict[str, float]:
        """Standardised logistic coefficients by feature, for the linear model only.

        Raises:
            RuntimeError: if the model is not fitted.
            TypeError: for a model without coefficients.
        """
        if self._clf is None:
            raise RuntimeError("model is not fitted")
        if self.kind is not ModelKind.LOGREG:
            raise TypeError("only the logistic model has coefficients")
        pipeline: Any = self._clf
        clf = pipeline.named_steps["clf"]
        return dict(zip(FEATURE_NAMES, (float(c) for c in clf.coef_[0]), strict=True))


class ReasonCodeBaseline:
    """The rate card most teams start with: the historical win rate for the reason code.

    Laplace-smoothed toward the overall rate so a code with two fights does not predict 0 or 1.
    """

    def __init__(self, *, prior_strength: float = 10.0) -> None:
        if prior_strength < 0:
            raise ValueError("prior_strength must be >= 0")
        self._strength = prior_strength
        self._overall = 0.0
        self._rates: dict[str, float] = {}

    def fit(
        self, packets: Sequence[ResponsePacket], outcomes: Sequence[RepresentmentOutcome]
    ) -> ReasonCodeBaseline:
        if len(packets) != len(outcomes):
            raise ValueError("packets and outcomes must be the same length")
        y = _labels(outcomes)
        _check_training(y)
        self._overall = float(y.mean())
        wins: dict[str, int] = defaultdict(int)
        total: dict[str, int] = defaultdict(int)
        for p, won in zip(packets, y, strict=True):
            total[p.reason.key] += 1
            wins[p.reason.key] += int(won)
        self._rates = {
            code: (wins[code] + self._strength * self._overall) / (n + self._strength)
            for code, n in total.items()
        }
        return self

    def predict(self, packets: Sequence[ResponsePacket]) -> FloatArray:
        if not self._rates:
            raise RuntimeError("model is not fitted")
        return np.array([self._rates.get(p.reason.key, self._overall) for p in packets], np.float64)


def constant_baseline(outcomes: Sequence[RepresentmentOutcome], n: int) -> FloatArray:
    """The overall fought win rate for ``n`` rows: the no-information reference for log loss."""
    return np.full(n, float(_labels(outcomes).mean()), dtype=np.float64)
