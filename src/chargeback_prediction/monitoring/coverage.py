"""Do the served prediction sets still cover what they promised?

A conformal guarantee assumes new traffic is exchangeable with the calibration window. Nothing
enforces that in production, so it has to be measured, and like calibration it can only be
measured on charges whose dispute window has closed. Only rows from the calibration's ``end``
onwards count: earlier rows chose the thresholds and would flatter them.

**Why the test is not a plain binomial one.** The guarantee holds on average over calibration
windows. For one fitted pair of thresholds the true coverage is itself random (approximately
``Beta``, with variance about ``t(1 − t) / (n_cal + 2)`` for target ``t``), and with a few
hundred calibration disputes that spread is as large as the sampling noise of the window being
tested. Ignoring it would page somebody for an unlucky calibration draw that is within the
method's own tolerance. The shortfall is therefore standardised by both sources::

    z = (target − observed) / sqrt(target (1 − target) (1 / n + 1 / (n_cal + 2)))

The test is one-sided: covering more than promised costs review volume but breaks no promise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt

from chargeback_prediction.conformal.calibration import ConformalCalibration
from chargeback_prediction.conformal.stats import wilson_interval
from chargeback_prediction.modeling import Classifier, FeatureMatrix, predict_risk
from chargeback_prediction.monitoring.monitor import MonitorConfig, Status

DEFAULT_MIN_LABELS = 20
"""Matured charges of a class needed before its coverage is judged."""


@dataclass(frozen=True, slots=True)
class CoverageCheck:
    """Coverage of one class in one span of matured traffic."""

    label: str
    n: int
    covered: int
    target: float
    shortfall_z: float
    """Positive when coverage is below target; ``nan`` with no rows."""
    status: Status

    @property
    def rate(self) -> float:
        return self.covered / self.n if self.n else float("nan")


@dataclass(frozen=True, slots=True)
class CoverageSpan:
    start: datetime
    end: datetime
    """Exclusive."""
    rows: int
    """Matured, post-calibration charges in the span."""
    dispute: CoverageCheck
    clean: CoverageCheck

    @property
    def status(self) -> Status:
        return max(self.dispute.status, self.clean.status)


@dataclass(frozen=True, slots=True)
class CoverageReport:
    calibration: ConformalCalibration
    windows: tuple[CoverageSpan, ...]
    pooled: CoverageSpan | None
    """All windows together, which has the most power; ``None`` before any label has matured."""
    pending_rows: int
    """Post-calibration charges whose dispute window is still open."""

    @property
    def status(self) -> Status:
        spans = self.windows + ((self.pooled,) if self.pooled else ())
        return max((s.status for s in spans), default=Status.PENDING)


def coverage_check(
    label: str,
    covered: npt.NDArray[np.bool_],
    *,
    target: float,
    n_calibration: int,
    config: MonitorConfig,
    min_labels: int = DEFAULT_MIN_LABELS,
) -> CoverageCheck:
    """One-sided shortfall test of ``covered`` against ``target`` (see the module docstring)."""
    n, k = int(covered.size), int(covered.sum())
    if n == 0:
        return CoverageCheck(label, 0, 0, target, float("nan"), Status.PENDING)
    variance = target * (1.0 - target) * (1.0 / n + 1.0 / (n_calibration + 2))
    z = (target - k / n) / math.sqrt(variance)
    if n < min_labels:
        status = Status.PENDING
    elif z >= config.z_alert:
        status = Status.ALERT
    elif z >= config.z_warn:
        status = Status.WARN
    else:
        status = Status.OK
    return CoverageCheck(label, n, k, target, z, status)


def monitor_coverage(
    model: Classifier,
    current: FeatureMatrix,
    calibration: ConformalCalibration,
    *,
    monitored_from: datetime,
    config: MonitorConfig | None = None,
    min_labels: int = DEFAULT_MIN_LABELS,
) -> CoverageReport:
    """Coverage of the served sets on matured traffic after the calibration window.

    Windows line up with :func:`~chargeback_prediction.monitoring.monitor` (same
    ``monitored_from`` and width), so a coverage row can be read next to its drift row.
    """
    cfg = config or MonitorConfig()
    stamps = np.array([t.timestamp() for t in current.created_at])
    eligible = stamps >= calibration.end.timestamp()
    pending = int((eligible & ~current.mature).sum())
    rows = current.subset(eligible & current.mature)
    if len(rows) == 0:
        return CoverageReport(calibration, (), None, pending)

    predictor = calibration.predictor
    covered = predictor.sets(predict_risk(model, rows.X)).covers(rows.y)
    row_stamps = np.array([t.timestamp() for t in rows.created_at])

    def span(lo: datetime, hi: datetime, mask: npt.NDArray[np.bool_]) -> CoverageSpan:
        hit, y = covered[mask], rows.y[mask]
        dispute, clean = (
            coverage_check(
                label,
                hit[members],
                target=1.0 - alpha,
                n_calibration=n_cal,
                config=cfg,
                min_labels=min_labels,
            )
            for label, members, alpha, n_cal in (
                ("dispute", y, predictor.alpha_dispute, predictor.n_dispute),
                ("clean", ~y, predictor.alpha_clean, predictor.n_clean),
            )
        )
        return CoverageSpan(lo, hi, int(mask.sum()), dispute, clean)

    step = timedelta(days=cfg.window_days)
    windows: list[CoverageSpan] = []
    lo = monitored_from
    while lo <= rows.created_at[-1]:
        mask = (row_stamps >= lo.timestamp()) & (row_stamps < (lo + step).timestamp())
        if mask.any():
            windows.append(span(lo, lo + step, mask))
        lo += step
    pooled = span(calibration.end, lo, np.ones(len(rows), dtype=np.bool_))
    return CoverageReport(calibration, tuple(windows), pooled, pending)


# --------------------------------------------------------------------------- rendering


def _cell(c: CoverageCheck) -> str:
    if c.n == 0:
        return "—"
    low, high = wilson_interval(c.covered, c.n)
    return f"{c.rate:.1%} [{low:.1%}, {high:.1%}] of {c.n:,}"


def summary_lines(report: CoverageReport) -> list[str]:
    """Plain-text summary for the terminal."""
    cal = report.calibration
    lines = [
        f"conformal coverage ({cal.calibration_id}, calibrated up to {cal.end:%Y-%m-%d}; "
        f"targets: dispute {1 - cal.predictor.alpha_dispute:.0%}, "
        f"clean {1 - cal.predictor.alpha_clean:.0%}):"
    ]
    if report.pooled is None:
        lines.append(f"  pending: no matured labels yet ({report.pending_rows:,} charges waiting)")
        return lines
    for name, s in (*((f"{w.start:%Y-%m-%d}", w) for w in report.windows), ("all", report.pooled)):
        parts = [
            f"{c.label} {f'{c.rate:.1%}' if c.n else '—':>6} of {c.n:<6,} {c.status.label:<7}"
            for c in (s.dispute, s.clean)
        ]
        lines.append(f"  {name:<12}{'  '.join(parts)}".rstrip())
    return lines


def render_markdown(report: CoverageReport) -> str:
    cal = report.calibration
    p = cal.predictor
    lines = [
        "",
        "## Conformal coverage",
        "",
        f"Calibration `{cal.calibration_id}`: {cal.start:%Y-%m-%d} → {cal.end:%Y-%m-%d}, "
        f"{p.n_dispute:,} disputed and {p.n_clean:,} clean charges. Targets: "
        f"{1 - p.alpha_dispute:.0%} of disputes and {1 - p.alpha_clean:.0%} of clean charges "
        "have their label in the set. Matured charges after the calibration window only; "
        f"{report.pending_rows:,} more are still inside their dispute window.",
        "",
    ]
    if report.pooled is None:
        return "\n".join([*lines, "**Pending:** no post-calibration labels have matured yet.", ""])
    lines += [
        "| Window | Dispute coverage (95% CI) | Status | Clean coverage (95% CI) | Status |",
        "|---|---|---|---|---|",
    ]
    named = [(f"{w.start:%Y-%m-%d}", w) for w in report.windows] + [("all", report.pooled)]
    for name, s in named:
        lines.append(
            f"| {name} | {_cell(s.dispute)} | {s.dispute.status.label} "
            f"| {_cell(s.clean)} | {s.clean.status.label} |"
        )
    return "\n".join([*lines, ""])


def _check_json(c: CoverageCheck) -> dict[str, Any]:
    return {
        "n": c.n,
        "covered": c.covered,
        "target": c.target,
        "shortfall_z": None if math.isnan(c.shortfall_z) else c.shortfall_z,
        "status": c.status.label,
    }


def _span_json(s: CoverageSpan) -> dict[str, Any]:
    return {
        "start": s.start.isoformat(),
        "end": s.end.isoformat(),
        "rows": s.rows,
        "dispute": _check_json(s.dispute),
        "clean": _check_json(s.clean),
    }


def to_json(report: CoverageReport) -> dict[str, Any]:
    return {
        "calibration_id": report.calibration.calibration_id,
        "calibration": report.calibration.to_dict(),
        "status": report.status.label,
        "pending_rows": report.pending_rows,
        "windows": [_span_json(w) for w in report.windows],
        "pooled": None if report.pooled is None else _span_json(report.pooled),
    }
