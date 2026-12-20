"""Render a :class:`~chargeback_prediction.perf.PerfReport` as Markdown and JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chargeback_prediction.perf.benchmark import PerfReport


def _budget_for(report: PerfReport, name: str, size: int) -> float | None:
    if report.budget is None:
        return None
    return next(
        (b.p99_ms for b in report.budget.latency if b.case == name and b.batch_size == size), None
    )


def render_markdown(report: PerfReport) -> str:
    cfg, env, f = report.config, report.environment, report.features
    lines = [
        "# Scoring performance",
        "",
        f"Synthetic data, `{cfg.model.value}` model trained in-process, "
        f"{f.rows:,} approved charges. Measured on {env.machine} ({env.cpus} CPUs), "
        f"Python {env.python}, numpy {env.numpy}. {cfg.repeats} timed calls per case after "
        f"{cfg.warmup} warm-up calls; the HTTP cases run the FastAPI app in-process, so they "
        "include request parsing, validation, scoring and response encoding but not the "
        "network. Absolute numbers depend on the machine; the ratios are what carry over.",
        "",
        "## Batch feature pipeline",
        "",
        "| engine | median | rows/s |",
        "|---|---:|---:|",
        f"| reference (`build_features`) | {f.reference_ms:,.0f} ms | "
        f"{f.rows / f.reference_ms * 1000:,.0f} |",
        f"| vectorised (`build_feature_frame`) | {f.vectorized_ms:,.0f} ms | "
        f"{f.rows / f.vectorized_ms * 1000:,.0f} |",
        "",
        f"The vectorised pipeline is **{f.speedup:.1f}x** faster; the two matrices differ by at "
        f"most {f.max_abs_diff:.1e}.",
        "",
        "## Scoring latency",
        "",
        "| case | rows | p50 | p90 | p99 | max | rows/s (p50) | p99 budget |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report.cases:
        s = c.stats
        limit = _budget_for(report, c.name, c.batch_size)
        lines.append(
            f"| `{c.name}` | {c.batch_size:,} | {s.p50_ms:.2f} ms | {s.p90_ms:.2f} ms | "
            f"{s.p99_ms:.2f} ms | {s.max_ms:.2f} ms | {c.rows_per_second:,.0f} | "
            f"{'-' if limit is None else f'{limit:g} ms'} |"
        )
    lines += _ratio_section(report)
    lines += ["", "## Budget", ""]
    if report.budget is None:
        lines.append("No budget was supplied.")
    elif report.ok:
        lines.append("Every budget was met.")
    else:
        lines.append("**Budget missed:**")
        lines += [f"- {v}" for v in report.violations]
    return "\n".join(lines) + "\n"


def _ratio_section(report: PerfReport) -> list[str]:
    pairs = [
        (c, report.case("http.score", c.batch_size))
        for c in report.cases
        if c.name == "http.score_batch"
    ]
    rows = [
        f"| {c.batch_size:,} | {c.stats.p50_ms:.2f} ms | {row.stats.p50_ms:.2f} ms | "
        f"{row.stats.p50_ms / c.stats.p50_ms:.1f}x |"
        for c, row in pairs
        if row is not None
    ]
    if not rows:
        return []
    return [
        "",
        "## `/v1/score:batch` vs. `/v1/score`",
        "",
        "| rows | `:batch` p50 | `/v1/score` p50 | `:batch` is faster by |",
        "|---:|---:|---:|---:|",
        *rows,
    ]


def to_json(report: PerfReport) -> dict[str, Any]:
    data = asdict(report)
    data["config"]["model"] = report.config.model.value
    data["ok"] = report.ok
    data["features"]["speedup"] = report.features.speedup
    for case, source in zip(data["cases"], report.cases, strict=True):
        case["rows_per_second"] = source.rows_per_second
    data["violations"] = [str(v) for v in report.violations]
    return data


def write_artifacts(report: PerfReport, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    md, js = out / "report.md", out / "report.json"
    md.write_text(render_markdown(report), encoding="utf-8")
    js.write_text(json.dumps(to_json(report), indent=2) + "\n", encoding="utf-8")
    return {"report": md, "json": js}
