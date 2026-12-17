"""Per-segment calibration checks for ``cbp monitor``.

The windowed monitor tests the aggregate dispute count, where over-prediction on one segment
cancels under-prediction on another. This check asks the same question per segment. A single
30-day window leaves most segments with a handful of disputes, so matured charges are pooled
over the whole monitored period, and the exact tests are Holm-corrected so that adding a
dimension does not make the pager louder.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from chargeback_prediction.modeling import Classifier, FeatureMatrix, predict_risk
from chargeback_prediction.monitoring.monitor import Status
from chargeback_prediction.segments.labels import Dimension, SegmentLabels, ordered_values
from chargeback_prediction.segments.stats import calibration_p_value, holm_adjust


@dataclass(frozen=True, slots=True)
class SegmentMonitorConfig:
    warn_alpha: float = 0.05
    alert_alpha: float = 0.01
    """Family-wise error rates for the two levels."""
    min_labeled_rows: int = 500
    """Matured charges needed, over the whole monitored period, before any segment is judged."""

    def __post_init__(self) -> None:
        if not 0.0 < self.alert_alpha < self.warn_alpha < 1.0:
            raise ValueError("need 0 < alert_alpha < warn_alpha < 1")
        if self.min_labeled_rows < 1:
            raise ValueError("min_labeled_rows must be >= 1")

    def status(self, adjusted_p: float) -> Status:
        if adjusted_p < self.alert_alpha:
            return Status.ALERT
        if adjusted_p < self.warn_alpha:
            return Status.WARN
        return Status.OK


@dataclass(frozen=True, slots=True)
class SegmentCheck:
    dimension: Dimension
    value: str
    rows: int
    observed: int
    expected: float
    adjusted_p: float
    status: Status


@dataclass(frozen=True, slots=True)
class SegmentMonitorReport:
    config: SegmentMonitorConfig
    matured_rows: int
    checks: tuple[SegmentCheck, ...]
    """Empty until enough labels have matured."""

    @property
    def status(self) -> Status:
        return max((c.status for c in self.checks), default=Status.PENDING)


def monitor_segments(
    model: Classifier,
    matrix: FeatureMatrix,
    labels: SegmentLabels,
    monitored_from: datetime,
    config: SegmentMonitorConfig | None = None,
) -> SegmentMonitorReport:
    """Test calibration by segment on the matured charges at or after ``monitored_from``."""
    cfg = config or SegmentMonitorConfig()
    stamps = np.array([t.timestamp() for t in matrix.created_at])
    rows = matrix.subset((stamps >= monitored_from.timestamp()) & matrix.mature)
    if len(rows) < cfg.min_labeled_rows:
        return SegmentMonitorReport(config=cfg, matured_rows=len(rows), checks=())

    scores = predict_risk(model, rows.X)
    cells = []
    for dim in Dimension:
        column = labels.column(dim, rows.transaction_ids)
        for value in ordered_values(dim, column):
            m = column == value
            observed = int(rows.y[m].sum())
            cells.append((dim, value, int(m.sum()), observed, scores[m]))
    adjusted = holm_adjust([calibration_p_value(obs, p) for *_, obs, p in cells])
    checks = tuple(
        SegmentCheck(
            dimension=dim,
            value=value,
            rows=n,
            observed=obs,
            expected=float(p.sum()),
            adjusted_p=adj,
            status=cfg.status(adj),
        )
        for (dim, value, n, obs, p), adj in zip(cells, adjusted, strict=True)
    )
    return SegmentMonitorReport(config=cfg, matured_rows=len(rows), checks=checks)


def _p(x: float) -> str:
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def summary_lines(report: SegmentMonitorReport) -> list[str]:
    """Console summary: the verdict, then one line per segment that is not ok."""
    if not report.checks:
        return [
            f"segments: pending ({report.matured_rows:,} matured charges, need "
            f"{report.config.min_labeled_rows:,})"
        ]
    lines = [
        f"segments: {report.status.label} ({len(report.checks)} segments, "
        f"{report.matured_rows:,} matured charges)"
    ]
    lines += [
        f"  {c.status.label:<6}{c.dimension.value}={c.value}: {c.observed} disputes vs. "
        f"{c.expected:.1f} expected (Holm p {_p(c.adjusted_p)})"
        for c in report.checks
        if c.status is not Status.OK
    ]
    return lines


def render_markdown(report: SegmentMonitorReport) -> str:
    cfg = report.config
    lines = ["## Calibration by segment", ""]
    if not report.checks:
        lines += [
            f"Pending: {report.matured_rows:,} matured charges since the training date, "
            f"{cfg.min_labeled_rows:,} needed.",
            "",
        ]
        return "\n".join(lines)
    lines += [
        f"**{report.status.label.upper()}.** {report.matured_rows:,} matured charges pooled over "
        "the monitored period. Exact Poisson-binomial tests, Holm-corrected over all "
        f"{len(report.checks)} segments (warn p < {cfg.warn_alpha}, alert p < {cfg.alert_alpha}).",
        "",
        "| Dimension | Segment | Charges | Disputes obs. / exp. | p (Holm) | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    lines += [
        f"| {c.dimension.label} | `{c.value}` | {c.rows:,} | {c.observed} / {c.expected:.1f} "
        f"| {_p(c.adjusted_p)} | {c.status.label} |"
        for c in report.checks
    ]
    lines.append("")
    return "\n".join(lines)


def to_json(report: SegmentMonitorReport) -> dict[str, Any]:
    checks: Sequence[SegmentCheck] = report.checks
    return {
        "status": report.status.label,
        "matured_rows": report.matured_rows,
        "checks": [
            {
                "dimension": c.dimension.value,
                "value": c.value,
                "rows": c.rows,
                "observed": c.observed,
                "expected": c.expected,
                "adjusted_p": c.adjusted_p,
                "status": c.status.label,
            }
            for c in checks
        ],
    }
