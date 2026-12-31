"""Markdown, JSON and a figure for the adaptive-calibration backtest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: CI and servers have no display

import matplotlib.pyplot as plt

from chargeback_prediction.conformal.adaptive import Scheme
from chargeback_prediction.conformal.adaptive_run import AdaptiveReport, SchemeResult

FIGURE = "adaptive.png"
_COLOURS = {
    Scheme.STATIC: "#7f7f7f",
    Scheme.ROLLING: "#1f77b4",
    Scheme.ACI: "#ff7f0e",
    Scheme.ROLLING_ACI: "#2ca02c",
}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def headline(report: AdaptiveReport) -> str:
    """What happened to each class under static calibration and the closest alternative."""
    static = report.result(Scheme.STATIC)
    others = [r for r in report.results if r.scheme is not Scheme.STATIC]
    clauses = []
    for label in ("dispute", "clean"):
        closest = min(others, key=lambda r: r.mean_gap(label))
        verdict = "better" if closest.mean_gap(label) < static.mean_gap(label) else "no better"
        clauses.append(
            f"{_pct(static.mean_gap(label))} on {label} charges (best alternative, "
            f"{closest.scheme.value}: {_pct(closest.mean_gap(label))}, {verdict})"
        )
    return (
        f"Over {len(report.origins)} walk-forward windows, static calibration's coverage sat an "
        f"average distance from target of {' and '.join(clauses)}."
    )


def caveats(report: AdaptiveReport) -> list[str]:
    cfg = report.config
    notes = [
        "Rolling calibration gives up the split-conformal guarantee under drift just as static "
        "calibration does; ACI's bound is on the long-run average miss rate, not on any one "
        "window.",
        f"Labels mature after {cfg.label_gap_days} days, so no scheme can react to a shift "
        "sooner than that.",
    ]
    if report.first_feedback_window is None:
        notes.append(
            "No window was late enough to receive feedback, so the adaptive schemes are "
            "identical to their non-adaptive forms. Use a longer history."
        )
    else:
        notes.append(
            f"The first {report.first_feedback_window} windows could not receive any feedback; "
            f"ACI had {len(report.origins) - report.first_feedback_window} updates, too few for "
            "its long-run bound to say much."
        )
    notes.append(
        "The step size and calibration width were fixed before looking at results. Choosing "
        "them from the tables below would be tuning on the test windows."
    )
    return notes


def _summary_row(r: SchemeResult) -> str:
    n = len(r.windows)
    d, c, v = r.dispute_coverage, r.clean_coverage, r.vs_static_per_1k
    return (
        f"| {r.scheme.value} | {_pct(d.rate)} | {_pct(r.worst('dispute'))} | "
        f"{r.windows_below_target('dispute')}/{n} | {_pct(c.rate)} | {_pct(r.worst('clean'))} | "
        f"{r.windows_below_target('clean')}/{n} | {_pct(r.queue_share)} | {r.cost_per_1k:,.0f} | "
        f"{v.estimate:+,.0f} [{v.low:+,.0f}, {v.high:+,.0f}] |"
    )


_SUMMARY_HEADER = [
    "| scheme | dispute coverage | worst window | windows below | clean coverage | worst window |"
    " windows below | queue share | cost / 1k | saving vs. static / 1k |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
]


def render_markdown(report: AdaptiveReport) -> str:
    cfg = report.config
    lines = [
        "# Adaptive conformal calibration under drift",
        "",
        f"{cfg.model.label} on synthetic data, trained once on {report.train_rows:,} charges "
        f"before {report.train_end:%Y-%m-%d} and then frozen. Static calibration window "
        f"{report.calibration_start:%Y-%m-%d} to {report.calibration_end:%Y-%m-%d}; "
        f"{len(report.origins)} windows of {cfg.step_days} days from "
        f"{report.origins[0]:%Y-%m-%d}. Label gap {cfg.label_gap_days} days. Target coverage "
        f"{_pct(1 - cfg.alpha_dispute)} of disputes, {_pct(1 - cfg.alpha_clean)} of clean "
        f"charges. ACI step size {cfg.gamma:g}.",
        "",
        f"**{headline(report)}**",
        "",
        "## Schemes compared",
        "",
        '"Windows below" counts windows whose whole Wilson interval sits under the target. '
        f'Cost prices the review queue (every charge with "dispute" in its set, USD '
        f"{cfg.desk.cost_usd:g} per review, {cfg.desk.accuracy:.0%} accurate) with paired "
        f"{cfg.level:.0%} bootstrap intervals.",
        "",
        *_SUMMARY_HEADER,
        *(_summary_row(r) for r in report.results),
    ]
    names = " | ".join(r.scheme.value for r in report.results)
    rule = "|---|---:|" + "---:|" * len(report.results)
    for label in ("dispute", "clean"):
        lines += [
            "",
            f"## {label.capitalize()} coverage by window",
            "",
            f"| window from | {label}s | {names} |",
            rule,
        ]
        for i, first in enumerate(report.results[0].windows):
            count = first.disputes if label == "dispute" else first.n - first.disputes
            cells = []
            for r in report.results:
                w = r.windows[i]
                row = w.dispute_coverage if label == "dispute" else w.clean_coverage
                cells.append(f"**{_pct(row.rate)}**" if row.below_target else _pct(row.rate))
            lines.append(f"| {first.start:%Y-%m-%d} | {count:,} | " + " | ".join(cells) + " |")
        lines += ["", "Bold: the window's interval lies wholly below target."]
    lines += [
        "",
        "## ACI step size",
        "",
        "Plain ACI at other step sizes. A step of 0 is static calibration.",
        "",
        *_SUMMARY_HEADER,
    ]
    everything = sorted((report.result(Scheme.ACI), *report.sensitivity), key=lambda r: r.gamma)
    lines += [
        _summary_row(r).replace("| aci |", f"| aci, γ = {r.gamma:g} |", 1) for r in everything
    ]
    lines += ["", "## Caveats", ""]
    lines += [f"- {n}" for n in caveats(report)]
    return "\n".join(lines) + "\n"


def _scheme_json(r: SchemeResult) -> dict[str, Any]:
    v = r.vs_static_per_1k
    return {
        "scheme": r.scheme.value,
        "gamma": r.gamma,
        "dispute_coverage": r.dispute_coverage.rate,
        "clean_coverage": r.clean_coverage.rate,
        "queue_share": r.queue_share,
        "cost_per_1k": r.cost_per_1k,
        "vs_static_per_1k": [v.estimate, v.low, v.high],
        "windows": [
            {
                "from": w.start.isoformat(),
                "n": w.n,
                "disputes": w.disputes,
                "dispute_coverage": w.dispute_coverage.rate if w.disputes else None,
                "clean_coverage": w.clean_coverage.rate if w.n > w.disputes else None,
                "queue_share": w.queue_share,
                "alpha_dispute": w.alpha_dispute,
                "alpha_clean": w.alpha_clean,
            }
            for w in r.windows
        ],
    }


def to_json(report: AdaptiveReport) -> dict[str, Any]:
    cfg = report.config
    return {
        "model": cfg.model.value,
        "alpha_dispute": cfg.alpha_dispute,
        "alpha_clean": cfg.alpha_clean,
        "gamma": cfg.gamma,
        "label_gap_days": cfg.label_gap_days,
        "train_rows": report.train_rows,
        "calibration": [
            report.calibration_start.isoformat(),
            report.calibration_end.isoformat(),
        ],
        "first_feedback_window": report.first_feedback_window,
        "schemes": [_scheme_json(r) for r in report.results],
        "sensitivity": [_scheme_json(r) for r in report.sensitivity],
        "headline": headline(report),
    }


def plot(report: AdaptiveReport, path: Path) -> None:
    """Coverage by window for each class, and the dispute miss rate each scheme used."""
    cfg = report.config
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    xs = list(range(len(report.origins)))
    for r in report.results:
        colour = _COLOURS[r.scheme]
        dispute = [w.dispute_coverage.rate for w in r.windows]
        clean = [w.clean_coverage.rate for w in r.windows]
        axes[0].plot(xs, dispute, "o-", ms=3, color=colour, label=r.scheme.value)
        axes[1].plot(xs, clean, "o-", ms=3, color=colour, label=r.scheme.value)
        if r.scheme.adapts:
            axes[2].plot(xs, [w.alpha_dispute for w in r.windows], color=colour, label="dispute")
            axes[2].plot(
                xs, [w.alpha_clean for w in r.windows], ls=":", color=colour, label="clean"
            )
    axes[0].axhline(1 - cfg.alpha_dispute, color="black", ls="--", lw=1)
    axes[1].axhline(1 - cfg.alpha_clean, color="black", ls="--", lw=1)
    axes[0].set_title("Dispute coverage (dashed: target)")
    axes[1].set_title("Clean coverage (dashed: target)")
    axes[2].set_title("Adapted miss rate α: aci (orange), rolling+aci (green); dotted = clean")
    axes[0].legend(frameon=False, ncol=4, loc="lower left")
    axes[2].set_xticks(xs, [f"{o:%Y-%m}" for o in report.origins], rotation=45, ha="right")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_artifacts(report: AdaptiveReport, out_dir: Path) -> dict[str, Path]:
    """Write ``report.md``, ``adaptive.json`` and ``adaptive.png``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "report": out_dir / "report.md",
        "metrics": out_dir / "adaptive.json",
        "figure": out_dir / FIGURE,
    }
    plot(report, paths["figure"])
    paths["report"].write_text(render_markdown(report), encoding="utf-8")
    paths["metrics"].write_text(json.dumps(to_json(report), indent=2) + "\n", encoding="utf-8")
    return paths
