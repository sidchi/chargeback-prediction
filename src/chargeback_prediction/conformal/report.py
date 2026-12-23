"""Markdown, JSON and a figure for the conformal evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: CI and servers have no display

import matplotlib.pyplot as plt

from chargeback_prediction.conformal.run import ConformalReport, CoverageRow, FrontierRow
from chargeback_prediction.evaluation.bootstrap import Interval

FIGURE = "conformal.png"
_MIN_MONTH_DISPUTES = 20
"""Months with fewer disputes than this are drawn but not called under-covered."""


def _pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.1f}%"


def _cov(c: CoverageRow) -> str:
    if c.n == 0:
        return "n/a"
    return f"{_pct(c.rate)} [{_pct(c.low)}, {_pct(c.high)}]"


def _usd(i: Interval) -> str:
    return f"{i.estimate:,.0f} [{i.low:,.0f}, {i.high:,.0f}]"


def _signed(i: Interval) -> str:
    return f"{i.estimate:+,.0f} [{i.low:+,.0f}, {i.high:+,.0f}]"


def _verdict(c: CoverageRow) -> str:
    if c.n == 0:
        return "no rows"
    if c.below_target:
        return "**below target**"
    return "meets target" if c.rate >= c.target else "within noise of target"


def under_covered_months(report: ConformalReport) -> list[str]:
    """Months where the dispute-coverage interval sits wholly below the target."""
    return [
        m.month
        for m in report.months
        if m.disputes >= _MIN_MONTH_DISPUTES and m.dispute_coverage.below_target
    ]


def headline(report: ConformalReport) -> str:
    d, c = report.dispute_coverage, report.clean_coverage
    queue = next(
        (f for f in report.frontier if math.isclose(f.alpha, report.config.alpha_dispute)), None
    )
    parts = [
        f"On the test window the sets cover {_pct(d.rate)} of disputes (target {_pct(d.target)}) "
        f"and {_pct(c.rate)} of clean charges (target {_pct(c.target)}); when calibration and "
        f"test rows are shuffled together the same procedure covers "
        f"{_pct(report.control[0].rate)} and {_pct(report.control[1].rate)}."
    ]
    if d.below_target or c.below_target:
        short = " and ".join(f"{x.label} coverage" for x in (d, c) if x.below_target)
        parts.append(
            f"The shortfall in {short} on the real split, absent in the shuffled control, points "
            "to distribution shift between the calibration and test windows rather than a "
            "calibration bug."
        )
    if queue is not None:
        parts.append(
            f'Reviewing every charge whose set contains "dispute" queues '
            f"{_pct(queue.queue_share)} of traffic to catch "
            f"{_pct(queue.coverage.rate)} of disputes."
        )
    return " ".join(parts)


def caveats(report: ConformalReport) -> list[str]:
    cfg, pred = report.config, report.predictor
    notes = [
        "The guarantee is marginal over calibration draws and per class, not per charge: it "
        'says 90% of disputes land in a set containing "dispute", not that any one set is right '
        "with 90% probability. It needs calibration and test rows to be exchangeable; "
        "`cbp monitor` and the monthly table below are how to notice when they stop being."
    ]
    if pred.is_trivial:
        notes.append(
            f"A class has too few calibration rows ({pred.n_dispute} disputes, {pred.n_clean} "
            "clean) for its level, so its label is always in the set. Calibrate on more data "
            "or raise alpha."
        )
    elif pred.n_dispute < 100:
        notes.append(
            f"Only {pred.n_dispute} disputes calibrate the dispute threshold, so it is itself "
            "noisy (the expected coverage is exact, any one calibration set varies around it)."
        )
    if report.dispute_coverage.below_target or report.clean_coverage.below_target:
        notes.append(
            "Coverage on the newest window is below target. Calibrate on the most recent mature "
            "window, shorten the label gap only if you accept its optimism, or use an adaptive "
            "scheme that updates thresholds as labels arrive."
        )
    notes.append(
        f"Review desk figures (USD {cfg.desk.cost_usd:g} per review, {cfg.desk.accuracy:.0%} "
        "accurate) and the cost model are illustrative. The sets ignore the charge amount; the "
        "expected-cost rule does not, which is most of why it is cheaper."
    )
    return notes


def render_markdown(report: ConformalReport) -> str:
    cfg, sp, pred = report.config, report.split, report.predictor
    lines = [
        "# Conformal prediction sets",
        "",
        f"{cfg.model.label} on synthetic data. Class-conditional (Mondrian) split-conformal sets "
        f"calibrated on a held-out window, tested on the newest one. Target miss rates: "
        f"disputes α = {cfg.alpha_dispute:g}, clean charges α = {cfg.alpha_clean:g}.",
        "",
        f"**{headline(report)}**",
        "",
        "## Windows",
        "",
        "| window | from | rows | disputes | dispute rate |",
        "|---|---|---:|---:|---:|",
        f"| train | start | {len(sp.train):,} | {int(sp.train.y.sum()):,} | "
        f"{_pct(sp.train.positive_rate)} |",
        f"| calibration | {sp.cal_start:%Y-%m-%d} | {len(sp.calibration):,} | "
        f"{int(sp.calibration.y.sum()):,} | {_pct(sp.calibration.positive_rate)} |",
        f"| test | {sp.cutoff:%Y-%m-%d} | {len(sp.test):,} | {int(sp.test.y.sum()):,} | "
        f"{_pct(sp.test.positive_rate)} |",
        "",
        f"Label gaps of {cfg.label_gap_days} days precede the calibration and test windows; "
        f"{sp.dropped_in_gaps:,} rows inside them and {sp.dropped_immature:,} immature rows were "
        "left out.",
        "",
        'Calibrated thresholds: "dispute" is in the set when the score is at least '
        f'{pred.dispute_cutoff:.4f}; "clean" is in the set when the score is at most '
        f"{pred.clean_cutoff:.4f}.",
        "",
        "## Does the guarantee hold?",
        "",
        f"| class | test rows | covered | target | observed {cfg.level:.0%} interval | verdict |"
        " shuffled control |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for row, ctrl in zip(report.coverage, report.control, strict=True):
        lines.append(
            f"| {row.label} | {row.n:,} | {row.covered:,} | {_pct(row.target)} | {_cov(row)} | "
            f"{_verdict(row)} | {_cov(ctrl)} |"
        )
    lines += [
        "",
        "The control pools the calibration and test rows, shuffles them, calibrates on one half "
        "and measures on the other. There the rows are exchangeable by construction, so the "
        "guarantee must hold. A gap between the two columns is the data changing over time, "
        "not a defect in the method.",
        "",
        "## What the sets say",
        "",
        f"Mean set size {report.mean_set_size:.2f}.",
        "",
        "| set | decision | charges | share | disputes | dispute rate |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for b in report.bands:
        lines.append(
            f"| `{b.band.set_notation}` | {b.band.label} | {b.n:,} | {_pct(b.share)} | "
            f"{b.disputes:,} | {_pct(b.dispute_rate)} |"
        )
    lines += [
        "",
        "## What a recall guarantee costs",
        "",
        '"Dispute is in the set" is a score cutoff with a proven recall. The table sweeps the '
        "miss rate α and shows the review queue each level needs. *Naive* is the cutoff a team "
        "would pick from training-set scores alone, with no calibration window and no "
        "guarantee. The last two columns price the queue on the cost model: every charge in "
        "it goes to the desk, the rest ship.",
        "",
        "| α | cutoff | dispute coverage | naive coverage | queue share | queue precision | "
        "cost / 1k | vs. expected-cost rule / 1k |",
        "|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for f in report.frontier:
        flag = " (trivial)" if f.trivial else ""
        lines.append(
            f"| {f.alpha:g}{flag} | {f.cutoff:.4f} | {_cov(f.coverage)} | {_cov(f.naive_coverage)} "
            f"| {_pct(f.queue_share)} | {_pct(f.queue_precision)} | {f.cost_per_1k:,.0f} | "
            f"{_signed(f.vs_expected_cost_per_1k)} |"
        )
    lines += [
        "",
        "## Over time",
        "",
        "Coverage by month of the test window, at the configured α. Exchangeability is an "
        "assumption about the future; this is where it is checked.",
        "",
        "| month | charges | disputes | dispute coverage | clean coverage |",
        "|---|---:|---:|---|---|",
    ]
    for m in report.months:
        lines.append(
            f"| {m.month} | {m.n:,} | {m.disputes:,} | {_cov(m.dispute_coverage)} | "
            f"{_cov(m.clean_coverage)} |"
        )
    flagged = under_covered_months(report)
    lines += [
        "",
        (
            "Months with at least "
            f"{_MIN_MONTH_DISPUTES} disputes whose interval sits wholly below target: "
            + (", ".join(flagged) if flagged else "none")
            + "."
        ),
        "",
        "## Cost comparison (USD per 1,000 charges)",
        "",
        f"Review desk: USD {cfg.desk.cost_usd:g} per review, {cfg.desk.accuracy:.0%} accurate "
        f"(illustrative). {cfg.level:.0%} bootstrap intervals, stratified by label.",
        "",
        "| policy | cost / 1k | saving vs. approve-all |",
        "|---|---|---|",
    ]
    for p in report.policies:
        lines.append(f"| {p.label} | {_usd(p.cost_per_1k)} | {_signed(p.saving_vs_approve_all)} |")
    lines += [
        "",
        "Saving of the review queue over the expected-cost rule (positive means cheaper), by "
        "review cost and desk accuracy:",
        "",
        "| review cost | " + " | ".join(f"{a:.0%} accurate" for a in cfg.review_accuracies) + " |",
        "|---:|" + "---:|" * len(cfg.review_accuracies),
    ]
    for rc in cfg.review_costs:
        cells = [
            f"{s.vs_expected_cost_per_1k:+,.0f}"
            for s in report.sensitivity
            if s.review_cost_usd == rc
        ]
        lines.append(f"| USD {rc:g} | " + " | ".join(cells) + " |")
    lines += ["", "## Caveats", ""]
    lines += [f"- {n}" for n in caveats(report)]
    return "\n".join(lines) + "\n"


def _cov_json(c: CoverageRow) -> dict[str, Any]:
    return {
        "label": c.label,
        "n": c.n,
        "covered": c.covered,
        "target": c.target,
        "rate": None if c.n == 0 else c.rate,
        "low": None if c.n == 0 else c.low,
        "high": None if c.n == 0 else c.high,
        "below_target": c.below_target,
    }


def _clean(x: float) -> float | None:
    return None if math.isnan(x) or math.isinf(x) else x


def to_json(report: ConformalReport) -> dict[str, Any]:
    cfg, sp, pred = report.config, report.split, report.predictor
    return {
        "model": cfg.model.value,
        "alpha_dispute": cfg.alpha_dispute,
        "alpha_clean": cfg.alpha_clean,
        "label_gap_days": cfg.label_gap_days,
        "windows": {
            "train": {"rows": len(sp.train), "disputes": int(sp.train.y.sum())},
            "calibration": {
                "from": sp.cal_start.isoformat(),
                "rows": len(sp.calibration),
                "disputes": int(sp.calibration.y.sum()),
            },
            "test": {
                "from": sp.cutoff.isoformat(),
                "rows": len(sp.test),
                "disputes": int(sp.test.y.sum()),
            },
        },
        "thresholds": {
            "dispute_cutoff": _clean(pred.dispute_cutoff),
            "clean_cutoff": _clean(pred.clean_cutoff),
            "trivial": pred.is_trivial,
        },
        "coverage": [_cov_json(c) for c in report.coverage],
        "control": [_cov_json(c) for c in report.control],
        "mean_set_size": report.mean_set_size,
        "bands": [
            {
                "set": b.band.set_notation,
                "decision": b.band.label,
                "n": b.n,
                "share": b.share,
                "disputes": b.disputes,
            }
            for b in report.bands
        ],
        "frontier": [
            {
                "alpha": f.alpha,
                "cutoff": f.cutoff,
                "trivial": f.trivial,
                "coverage": _cov_json(f.coverage),
                "naive_coverage": _cov_json(f.naive_coverage),
                "queue_share": f.queue_share,
                "queue_precision": _clean(f.queue_precision),
                "cost_per_1k": f.cost_per_1k,
                "vs_expected_cost_per_1k": [
                    f.vs_expected_cost_per_1k.estimate,
                    f.vs_expected_cost_per_1k.low,
                    f.vs_expected_cost_per_1k.high,
                ],
            }
            for f in report.frontier
        ],
        "months": [
            {
                "month": m.month,
                "n": m.n,
                "disputes": m.disputes,
                "dispute_coverage": _cov_json(m.dispute_coverage),
                "clean_coverage": _cov_json(m.clean_coverage),
            }
            for m in report.months
        ],
        "policies": [
            {
                "label": p.label,
                "cost_per_1k": [p.cost_per_1k.estimate, p.cost_per_1k.low, p.cost_per_1k.high],
            }
            for p in report.policies
        ],
        "headline": headline(report),
    }


def plot(report: ConformalReport, path: Path) -> None:
    """Left: observed vs. target dispute coverage by α. Right: coverage by test month."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    fr: list[FrontierRow] = list(report.frontier)
    target = [1.0 - f.alpha for f in fr]
    ax1.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="target")
    ax1.errorbar(
        target,
        [f.coverage.rate for f in fr],
        yerr=[
            [f.coverage.rate - f.coverage.low for f in fr],
            [f.coverage.high - f.coverage.rate for f in fr],
        ],
        fmt="o-",
        color="#1f77b4",
        capsize=3,
        label="conformal (calibrated)",
    )
    ax1.plot(target, [f.naive_coverage.rate for f in fr], "s:", color="#d62728", label="naive")
    ax1.set_xlabel("target dispute coverage (1 − α)")
    ax1.set_ylabel("observed dispute coverage, test window")
    ax1.set_title("Coverage vs. target")
    ax1.legend(frameon=False)

    months = list(report.months)
    xs = list(range(len(months)))
    ax2.axhline(1.0 - report.config.alpha_dispute, color="0.6", ls="--", lw=1, label="target")
    rated = [m for m in months if m.disputes > 0]
    ax2.errorbar(
        [xs[months.index(m)] for m in rated],
        [m.dispute_coverage.rate for m in rated],
        yerr=[
            [m.dispute_coverage.rate - m.dispute_coverage.low for m in rated],
            [m.dispute_coverage.high - m.dispute_coverage.rate for m in rated],
        ],
        fmt="o",
        color="#1f77b4",
        capsize=3,
        label="dispute coverage",
    )
    ax2.set_xticks(xs, [m.month for m in months], rotation=45, ha="right")
    ax2.set_ylim(0.5, 1.02)
    ax2.set_title("Dispute coverage by test month")
    ax2.legend(frameon=False, loc="lower left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_artifacts(report: ConformalReport, out_dir: Path) -> dict[str, Path]:
    """Write ``report.md``, ``conformal.json`` and ``conformal.png``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "report": out_dir / "report.md",
        "metrics": out_dir / "conformal.json",
        "figure": out_dir / FIGURE,
    }
    plot(report, paths["figure"])
    paths["report"].write_text(render_markdown(report), encoding="utf-8")
    paths["metrics"].write_text(json.dumps(to_json(report), indent=2) + "\n", encoding="utf-8")
    return paths
