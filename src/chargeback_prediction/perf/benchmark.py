"""Measure batch feature building and scoring latency, and check it against a budget.

What is measured, on a freshly generated synthetic dataset and a model trained in-process (no
artifacts needed, so it runs the same on a laptop and in CI):

* **features**: the reference pipeline (:func:`~chargeback_prediction.features.build_features`)
  against the vectorised one (:func:`~chargeback_prediction.features.build_feature_frame`):
  wall time and the largest difference between their matrices (a benchmark that quietly
  compares two different computations would be worthless).
* **core.score**: :meth:`~chargeback_prediction.service.Scorer.score` on a matrix, the floor
  under every endpoint.
* **http.score**: ``POST /v1/score`` (row-wise JSON, at most 1,000 transactions).
* **http.score_batch**: ``POST /v1/score:batch`` (columnar JSON).

The HTTP cases run the real FastAPI app in-process through ``TestClient``: request parsing,
validation, scoring and response serialisation are all in the timing; the network, TLS and the
ASGI server are not. Request bodies are encoded once, outside the timer.

Budgets
-------
Latency on shared CI runners is noisy and machine-dependent, so a budget has two kinds of
limit. **Absolute p99 limits** are deliberately loose (about 10x what a laptop measures): they
exist to catch order-of-magnitude regressions such as a per-row Python loop sneaking into the
hot path, not 20% drift. **Ratio limits** compare two cases measured in the same run (batch
endpoint vs. row-wise endpoint, vectorised vs. reference features), so the machine speed
cancels out and they can be tight.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from chargeback_prediction.explain.run import background_sample
from chargeback_prediction.features import (
    FEATURE_NAMES,
    FEATURES,
    FeatureKind,
    build_feature_frame,
    build_features,
)
from chargeback_prediction.modeling import FeatureMatrix, ModelKind, TrainConfig, train_baselines
from chargeback_prediction.synthetic import GeneratorConfig, SyntheticDataset, generate

FloatArray = npt.NDArray[np.float64]

CORE = "core.score"
HTTP_ROWWISE = "http.score"
HTTP_BATCH = "http.score_batch"
CASE_NAMES = (CORE, HTTP_ROWWISE, HTTP_BATCH)

FEATURE_PARITY_TOLERANCE = 1e-9
"""Largest allowed difference between the two feature engines (dollar sums differ by ~1e-13)."""


@dataclass(frozen=True, slots=True)
class PerfConfig:
    customers: int = 5_000
    """Synthetic customers; 5,000 gives ~37,000 approved charges."""
    seed: int = 7
    batch_sizes: tuple[int, ...] = (1, 100, 1_000, 10_000)
    repeats: int = 40
    """Timed calls per case. p99 of 40 samples is close to the maximum: treat it as a
    worst-case-in-a-run figure, not a population percentile."""
    warmup: int = 3
    feature_repeats: int = 5
    model: ModelKind = ModelKind.LOGREG
    http: bool = True

    def __post_init__(self) -> None:
        if self.customers < 200:
            raise ValueError("customers must be at least 200 (the time split needs history)")
        if not self.batch_sizes or min(self.batch_sizes) < 1:
            raise ValueError("batch_sizes must be positive")
        if self.repeats < 2 or self.feature_repeats < 1 or self.warmup < 0:
            raise ValueError("repeats must be >= 2, feature_repeats >= 1 and warmup >= 0")


@dataclass(frozen=True, slots=True)
class LatencyStats:
    n: int
    p50_ms: float
    p90_ms: float
    p99_ms: float
    mean_ms: float
    max_ms: float

    @classmethod
    def from_seconds(cls, samples: Sequence[float]) -> LatencyStats:
        if not samples:
            raise ValueError("no samples")
        ms = np.asarray(samples, dtype=np.float64) * 1_000.0
        p50, p90, p99 = np.percentile(ms, [50, 90, 99])
        return cls(len(ms), float(p50), float(p90), float(p99), float(ms.mean()), float(ms.max()))


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    batch_size: int
    stats: LatencyStats

    @property
    def rows_per_second(self) -> float:
        """Throughput at the median latency."""
        return self.batch_size / (self.stats.p50_ms / 1_000.0)


@dataclass(frozen=True, slots=True)
class FeatureTiming:
    rows: int
    reference_ms: float
    vectorized_ms: float
    """Median wall time over ``feature_repeats`` runs."""
    max_abs_diff: float
    """Largest difference between the two matrices (0 up to dollar-sum rounding)."""

    @property
    def speedup(self) -> float:
        return self.reference_ms / self.vectorized_ms


@dataclass(frozen=True, slots=True)
class Environment:
    python: str
    machine: str
    cpus: int
    numpy: str

    @classmethod
    def detect(cls) -> Environment:
        return cls(
            python=sys.version.split()[0],
            machine=f"{platform.system()} {platform.machine()}",
            cpus=os.cpu_count() or 1,
            numpy=np.__version__,
        )


@dataclass(frozen=True, slots=True)
class LatencyBudget:
    case: str
    batch_size: int
    p99_ms: float


@dataclass(frozen=True, slots=True)
class RatioBudget:
    """``case`` may take at most ``max_p50_ratio`` times the median latency of ``over``."""

    case: str
    over: str
    batch_size: int
    max_p50_ratio: float


@dataclass(frozen=True, slots=True)
class Budget:
    min_feature_speedup: float | None = None
    latency: tuple[LatencyBudget, ...] = ()
    ratios: tuple[RatioBudget, ...] = ()


@dataclass(frozen=True, slots=True)
class Violation:
    what: str
    limit: str
    measured: str

    def __str__(self) -> str:
        return f"{self.what}: {self.measured} (limit {self.limit})"


@dataclass(frozen=True, slots=True)
class PerfReport:
    config: PerfConfig
    environment: Environment
    features: FeatureTiming
    cases: tuple[Case, ...]
    budget: Budget | None = None
    violations: tuple[Violation, ...] = field(default=())

    def case(self, name: str, batch_size: int) -> Case | None:
        return next((c for c in self.cases if c.name == name and c.batch_size == batch_size), None)

    @property
    def ok(self) -> bool:
        return not self.violations


# ----------------------------------------------------------------------- measuring


def _time_ms(fn: Callable[[], object], *, repeats: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return samples


def _median_ms(fn: Callable[[], object], repeats: int) -> float:
    return float(np.median(_time_ms(fn, repeats=repeats, warmup=1))) * 1_000.0


def _tile(X: FloatArray, n: int) -> FloatArray:
    """``n`` rows by cycling through ``X`` (batches larger than the dataset still score)."""
    return np.resize(X, (n, X.shape[1])) if n > len(X) else X[:n]


def _rowwise_body(X: FloatArray) -> bytes:
    transactions = [
        {
            "transaction_id": f"bench_{i}",
            "features": {
                spec.name: float(v) if spec.kind is FeatureKind.NUMERIC else int(v)
                for spec, v in zip(FEATURES, row, strict=True)
            },
        }
        for i, row in enumerate(X)
    ]
    return json.dumps({"transactions": transactions}).encode()


def _columnar_body(X: FloatArray) -> bytes:
    return json.dumps(
        {
            "columns": list(FEATURE_NAMES),
            "transaction_ids": [f"bench_{i}" for i in range(len(X))],
            "rows": X.tolist(),
        }
    ).encode()


def _measure_features(dataset: SyntheticDataset, repeats: int) -> FeatureTiming:
    reference = build_features(dataset)
    frame = build_feature_frame(dataset)
    expected = np.array([r.values for r in reference]).reshape(frame.X.shape)
    diff = float(np.abs(frame.X - expected).max()) if frame.X.size else 0.0
    return FeatureTiming(
        rows=len(frame),
        reference_ms=_median_ms(lambda: build_features(dataset), repeats),
        vectorized_ms=_median_ms(lambda: build_feature_frame(dataset), repeats),
        max_abs_diff=diff,
    )


def run_perf(config: PerfConfig | None = None, budget: Budget | None = None) -> PerfReport:
    """Generate data, train a model, measure everything, and check ``budget`` if given."""
    # Imported here: the service layer pulls in FastAPI, which `cbp features` does not need.
    from fastapi.testclient import TestClient

    from chargeback_prediction.service import Scorer, create_app

    cfg = config or PerfConfig()
    dataset = generate(GeneratorConfig(n_customers=cfg.customers, seed=cfg.seed))
    features = _measure_features(dataset, cfg.feature_repeats)

    matrix = FeatureMatrix.from_frame(build_feature_frame(dataset))
    trained = train_baselines(matrix, TrainConfig(models=(cfg.model,)))
    background = background_sample(trained.split.train, 200, seed=cfg.seed)
    scorer = Scorer.build(
        trained.models[cfg.model], cfg.model, background, model_id=f"{cfg.model.value}@bench"
    )

    cases: list[Case] = []

    def record(name: str, n: int, fn: Callable[[], object]) -> None:
        samples = _time_ms(fn, repeats=cfg.repeats, warmup=cfg.warmup)
        cases.append(Case(name, n, LatencyStats.from_seconds(samples)))

    for n in cfg.batch_sizes:
        X = _tile(matrix.X, n)
        record(CORE, n, lambda X=X: scorer.score(X))  # type: ignore[misc]

    if cfg.http:
        from chargeback_prediction.service.schemas import MAX_BATCH, MAX_COLUMNAR_BATCH

        headers = {"Content-Type": "application/json"}
        with TestClient(create_app(scorer)) as client:

            def post(url: str, body: bytes) -> Callable[[], object]:
                def call() -> object:
                    response = client.post(url, content=body, headers=headers)
                    if response.status_code != 200:
                        raise RuntimeError(f"{url} returned {response.status_code}")
                    return response

                return call

            for n in cfg.batch_sizes:
                X = _tile(matrix.X, n)
                if n <= MAX_BATCH:
                    record(HTTP_ROWWISE, n, post("/v1/score", _rowwise_body(X)))
                if n <= MAX_COLUMNAR_BATCH:
                    record(HTTP_BATCH, n, post("/v1/score:batch", _columnar_body(X)))

    report = PerfReport(cfg, Environment.detect(), features, tuple(cases), budget)
    if budget is None:
        return report
    return PerfReport(
        cfg, report.environment, features, report.cases, budget, check_budget(report, budget)
    )


# ------------------------------------------------------------------------- budgets


class BudgetError(ValueError):
    """The budget file is malformed."""


def load_budget(path: Path) -> Budget:
    """Read a TOML budget (see ``perf/budget.toml``).

    Raises:
        BudgetError: for unknown keys, unknown case names or non-positive limits, so a typo
            cannot silently disable a check.
        FileNotFoundError: if ``path`` does not exist.
    """
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise BudgetError(f"{path}: {exc}") from None
    _only(raw, {"features", "latency", "ratio"}, path.name)
    features: dict[str, Any] = raw.get("features", {})
    _only(features, {"min_speedup"}, "[features]")
    latency = tuple(_latency(e) for e in raw.get("latency", []))
    ratios = tuple(_ratio(e) for e in raw.get("ratio", []))
    speedup = features.get("min_speedup")
    if speedup is not None and not _positive(speedup):
        raise BudgetError("[features] min_speedup must be a positive number")
    return Budget(None if speedup is None else float(speedup), latency, ratios)


def _only(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise BudgetError(f"{where}: unknown keys {unknown}; allowed {sorted(allowed)}")


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


def _case(entry: dict[str, Any], key: str) -> str:
    name = entry.get(key)
    if name not in CASE_NAMES:
        raise BudgetError(f"{key} must be one of {list(CASE_NAMES)}, got {name!r}")
    return str(name)


def _latency(entry: dict[str, Any]) -> LatencyBudget:
    _only(entry, {"case", "batch_size", "p99_ms"}, "[[latency]]")
    size, limit = entry.get("batch_size"), entry.get("p99_ms")
    if not _positive(size) or not isinstance(size, int) or not _positive(limit):
        raise BudgetError(f"[[latency]] needs a positive integer batch_size and p99_ms: {entry}")
    return LatencyBudget(_case(entry, "case"), size, float(limit))  # type: ignore[arg-type]


def _ratio(entry: dict[str, Any]) -> RatioBudget:
    _only(entry, {"case", "over", "batch_size", "max_p50_ratio"}, "[[ratio]]")
    size, limit = entry.get("batch_size"), entry.get("max_p50_ratio")
    if not _positive(size) or not isinstance(size, int) or not _positive(limit):
        raise BudgetError(
            f"[[ratio]] needs a positive integer batch_size and max_p50_ratio: {entry}"
        )
    return RatioBudget(_case(entry, "case"), _case(entry, "over"), size, float(limit))  # type: ignore[arg-type]


def check_budget(report: PerfReport, budget: Budget) -> tuple[Violation, ...]:
    """Every way ``report`` misses ``budget``. A budget for a case that was not measured is
    itself a violation: otherwise renaming a case would quietly turn its check off."""
    found: list[Violation] = []
    f = report.features
    if f.max_abs_diff > FEATURE_PARITY_TOLERANCE:
        found.append(
            Violation(
                "features: vectorised vs. reference",
                f"max abs diff {FEATURE_PARITY_TOLERANCE:g}",
                f"{f.max_abs_diff:.3g}",
            )
        )
    if budget.min_feature_speedup is not None and f.speedup < budget.min_feature_speedup:
        found.append(
            Violation(
                "features: vectorised speedup",
                f">= {budget.min_feature_speedup:g}x",
                f"{f.speedup:.2f}x ({f.reference_ms:.0f} ms -> {f.vectorized_ms:.0f} ms)",
            )
        )
    for limit in budget.latency:
        case = report.case(limit.case, limit.batch_size)
        label = f"{limit.case} @ {limit.batch_size:,} rows: p99"
        if case is None:
            found.append(Violation(label, f"{limit.p99_ms:g} ms", "case was not measured"))
        elif case.stats.p99_ms > limit.p99_ms:
            found.append(Violation(label, f"{limit.p99_ms:g} ms", f"{case.stats.p99_ms:.1f} ms"))
    for ratio in budget.ratios:
        num, den = (
            report.case(ratio.case, ratio.batch_size),
            report.case(ratio.over, ratio.batch_size),
        )
        label = f"{ratio.case} / {ratio.over} @ {ratio.batch_size:,} rows: p50 ratio"
        if num is None or den is None:
            found.append(Violation(label, f"{ratio.max_p50_ratio:g}", "case was not measured"))
            continue
        measured = num.stats.p50_ms / den.stats.p50_ms
        if measured > ratio.max_p50_ratio:
            found.append(Violation(label, f"{ratio.max_p50_ratio:g}", f"{measured:.2f}"))
    return tuple(found)
