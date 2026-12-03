"""Shadow scoring: run the challenger on live traffic without letting it decide anything.

The promotion gate can only judge a challenger on *matured* labels, which arrive months after
the charge. Shadow scoring answers the questions that cannot wait: does the challenger load and
score in production, how far do its probabilities move from the champion's, and how many
decisions would actually flip if it were promoted? A challenger that would flip one decision
in five deserves a much harder look than one that would flip one in five hundred, whatever its
offline PR-AUC.

Shadow records are written after the response is sent, so the challenger adds no latency to
the caller and a challenger failure can never fail a request.
"""

from __future__ import annotations

import itertools
import json
import threading
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from chargeback_prediction.evaluation.costs import CostModel, expected_cost_decisions


@dataclass(frozen=True, slots=True)
class ShadowRecord:
    """Champion and challenger scores for one transaction the service answered."""

    scored_at: str
    """ISO-8601 UTC timestamp."""
    transaction_id: str
    amount_usd: float
    champion_id: str
    champion_probability: float
    challenger_id: str
    challenger_probability: float


class ShadowSink(Protocol):
    """Where shadow records go. Must be safe to call from several worker threads."""

    def write(self, records: Sequence[ShadowRecord]) -> None: ...


@dataclass
class MemoryShadowSink:
    """Keeps records in a list; for tests and notebooks."""

    records: list[ShadowRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def write(self, records: Sequence[ShadowRecord]) -> None:
        with self._lock:
            self.records.extend(records)


class JsonlShadowSink:
    """Appends one JSON object per record to a file.

    A stand-in for a log pipeline or a message queue: the point is the record shape, which
    :func:`summarize_shadow` reads back. One lock per sink keeps lines from interleaving
    across worker threads; run one service process per file.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, records: Sequence[ShadowRecord]) -> None:
        if not records:
            return
        payload = "".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in records)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(payload)


def read_shadow_log(path: Path) -> list[ShadowRecord]:
    """Records written by :class:`JsonlShadowSink`.

    Raises:
        ValueError: naming the first malformed line.
    """
    out: list[ShadowRecord] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                out.append(ShadowRecord(**json.loads(line)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from None
    return out


@dataclass(frozen=True, slots=True)
class ShadowSummary:
    """How a challenger's live scores differ from the champion's, for one model pair."""

    champion_id: str
    challenger_id: str
    rows: int
    mean_abs_difference: float
    p99_abs_difference: float
    rank_correlation: float
    """Spearman correlation of the two models' scores."""
    champion_block_rate: float
    challenger_block_rate: float
    disagreement_rate: float
    """Share of transactions where the expected-cost rule would decide differently."""

    def render(self) -> str:
        return "\n".join(
            [
                f"{self.champion_id} (champion) vs {self.challenger_id} (challenger)",
                f"  rows                 {self.rows:,}",
                f"  mean |Δp|            {self.mean_abs_difference:.4f}",
                f"  p99 |Δp|             {self.p99_abs_difference:.4f}",
                f"  rank correlation     {self.rank_correlation:.3f}",
                f"  would block          {self.champion_block_rate:.2%} → "
                f"{self.challenger_block_rate:.2%}",
                f"  decisions that flip  {self.disagreement_rate:.2%}",
            ]
        )


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, so ties (e.g. two identical feature vectors) don't bias the correlation."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    boundaries = np.flatnonzero(np.r_[True, sorted_x[1:] != sorted_x[:-1], True])
    for start, end in itertools.pairwise(boundaries):
        ranks[order[start:end]] = (start + end - 1) / 2.0
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize_shadow(
    records: Iterable[ShadowRecord], costs: CostModel | None = None
) -> list[ShadowSummary]:
    """One summary per (champion, challenger) pair, in order of first appearance."""
    cm = costs or CostModel()
    groups: dict[tuple[str, str], list[ShadowRecord]] = {}
    for r in records:
        groups.setdefault((r.champion_id, r.challenger_id), []).append(r)
    out: list[ShadowSummary] = []
    for (champ, chall), rows in groups.items():
        p_champ = np.array([r.champion_probability for r in rows], dtype=np.float64)
        p_chall = np.array([r.challenger_probability for r in rows], dtype=np.float64)
        amounts = np.array([r.amount_usd for r in rows], dtype=np.float64)
        b_champ = expected_cost_decisions(p_champ, amounts, cm)
        b_chall = expected_cost_decisions(p_chall, amounts, cm)
        diff = np.abs(p_chall - p_champ)
        out.append(
            ShadowSummary(
                champion_id=champ,
                challenger_id=chall,
                rows=len(rows),
                mean_abs_difference=float(diff.mean()),
                p99_abs_difference=float(np.percentile(diff, 99)),
                rank_correlation=_spearman(p_champ, p_chall),
                champion_block_rate=float(b_champ.mean()),
                challenger_block_rate=float(b_chall.mean()),
                disagreement_rate=float((b_champ != b_chall).mean()),
            )
        )
    return out
