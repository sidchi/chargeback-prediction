# Scoring performance

Two things were slow or awkward at volume, and a third needed to stay fixed once they were not:

1. **Building features** for a whole dataset went through one Python function call per charge
   (about 1.3 s for 37,000 charges).
2. **Scoring a large backfill** meant ten or more `/v1/score` calls of at most 1,000
   transactions, each one a JSON object per row with the 30 feature names repeated every time,
   validated field by field in Python.
3. **Nothing stopped them getting slow again.** Latency is only a property of the code if a
   build fails when it regresses.

This page covers the fix for each: a vectorised feature pipeline, a columnar bulk endpoint,
and `cbp bench` with a budget that CI enforces. The generated numbers are in
[performance/report.md](performance/report.md).

## Vectorised batch features

`build_features` (`features/pipeline.py`) stays as the **reference implementation**: one
readable function per charge, easy to audit against the feature table. `build_feature_frame`
(`features/vectorized.py`) computes the same 30 features for every charge at once and returns a
`FeatureFrame` (a dense `float64` matrix plus ids and labels). `cbp features` uses it by default;
`--engine reference` runs the old path.

**How a history question becomes one array operation.** "Authorization attempts by this
customer in the hour before this charge" is two binary searches in a per-customer sorted list.
To ask it for every charge in one `np.searchsorted`, all customers' events go into *one* sorted
array under the key `owner * stride + rank`, where `rank` is the event time's position among all
distinct event times:

- Sorting by that key groups events by customer and orders them in time within the customer.
- A query "events of customer `o` strictly before `t`" is the key
  `o * stride + (number of distinct event times < t)`: one global `searchsorted`, and the
  customer's first position (also one `searchsorted`) turns the position into a count.
- Using ranks instead of raw microseconds keeps keys small however long the history, and keeps
  the strict `<` exact: an event at exactly `t` is never visible to the charge at `t`, the same
  point-in-time rule as the reference.

Dollar sums are prefix sums over **integer cents**, so they are exact; the reference sums float
dollars, so `approved_usd_24h` differs from it by about 1e-13. Everything else is bit-identical.

**What stops it drifting from the reference.** `tests/test_vectorized.py` compares the two
engines on the default synthetic dataset and an earlier snapshot, and on hand-built edge cases:
events exactly on a window boundary and one microsecond outside it, simultaneous and future
events, "never happened" caps, disputes filed after the charge, cancel requests, mixed networks
and geographies, unknown customers, and the error cases. The benchmark also records the largest
difference between the two matrices on every run and fails the budget if it exceeds `1e-9`.
`cbp features --check-online` (batch vs. online parity) works on either engine's output.

## `POST /v1/score:batch`

`/v1/score` stays: it is the row-wise, self-describing contract, and every field is validated by
the same pydantic model that documents it in `/docs`. For bulk work the cost is in the shape of
the request, so `/v1/score:batch` changes the shape:

```json
{
  "columns": ["amount_usd", "is_initial", "..."],
  "transaction_ids": ["txn_1", "txn_2"],
  "rows": [[9.99, 0, "..."], [120.0, 1, "..."]]
}
```

```json
{
  "model_id": "logreg@4218dc11467c",
  "baseline_probability": 0.0185,
  "transaction_ids": ["txn_1", "txn_2"],
  "probabilities": [0.0123, 0.9412],
  "relative_risks": [0.66, 50.9]
}
```

- **Up to 50,000 rows** per request (about 10 MB of JSON), against 1,000 for `/v1/score`.
- **Names once, not per row**, so about a quarter of the bytes, and pydantic only checks shape
  (a list of lists of numbers). The *meaning* of the numbers is checked afterwards, for the
  whole matrix, in a few numpy passes (`service/batch.py`).
- **The same rules as `/v1/score`**: every feature present, none unknown or repeated (column
  order is free), flags 0/1, counts non-negative integers, the rest finite and non-negative. The
  422 names the first ten offenders as `txn_id (rows[i]): feature=value rule`, then counts the
  rest, so a systematically wrong column is one readable message, not 50,000.
- **Same scores**: `tests/test_batch_endpoint.py` pins the endpoint to `/v1/score` and to the
  offline model to within `1e-12`. A registry challenger shadow-scores bulk traffic exactly as
  it does `/v1/score`.

Trade-off: a columnar body is compact and fast but not self-describing row by row, and a
client that mis-orders `rows` relative to `columns` gets plausible-looking nonsense. Names are
matched, not positions assumed, which is why `columns` is required; a typed binary format such
as Arrow would remove the ambiguity and the JSON parse, and is the obvious next step if bulk
volume warrants it.

## `cbp bench` and the CI budget

```bash
uv run cbp bench                                        # measure, print, write artifacts/perf/
uv run cbp bench --budget perf/budget.toml              # also exit 1 if a limit is missed
uv run cbp bench --customers 20000 --batch-sizes 1 1000 20000 --model gbm
```

It generates a synthetic dataset, trains a model in-process (no artifacts needed, so it runs the
same on a laptop and in CI), and times:

| case | what it covers |
|---|---|
| features | reference vs. vectorised pipeline, wall time, and the largest difference between them |
| `core.score` | `Scorer.score` on a matrix, the floor under every endpoint |
| `http.score` | `POST /v1/score`, at most 1,000 transactions |
| `http.score_batch` | `POST /v1/score:batch` |

The HTTP cases run the real FastAPI app in-process via `TestClient`, so request parsing,
validation, scoring and response encoding are in the timing; the network, TLS and the ASGI
server are not. Request bodies are encoded once, outside the timer. Each case reports p50, p90,
p99 and max over 40 timed calls after 3 warm-up calls, plus rows per second at the median.

### The budget (`perf/budget.toml`)

Shared CI runners are slower than a laptop and noisy from run to run, so a single wall-clock
threshold either flakes or is too loose to mean anything. The budget uses two kinds of limit:

- **Ratios, which are tight.** Both sides are measured in the same run on the same machine, so
  the machine's speed cancels. Today: the vectorised features must be at least 3x faster than the
  reference (about 5-7x measured), and `/v1/score:batch` must take at most 0.75x the median time
  of `/v1/score` at 1,000 rows (about 0.35-0.5x measured).
- **Absolute p99 limits, which are loose** (roughly 5-10x the measured values). They catch
  order-of-magnitude regressions, such as a per-row Python loop or an accidental O(n²) in the
  hot path, not 20% drift.

A budget entry that names a case the run did not measure is itself a violation, so renaming a
case cannot quietly switch its check off, and a malformed or misspelt budget file is a usage
error rather than a pass. The CI `performance` job runs `cbp bench --budget perf/budget.toml`,
adds the report to the job summary and uploads it as an artifact. To tighten a limit, do it in
the same PR as the speed-up that justifies it.

### Reading the numbers

- p99 of 40 samples is nearly the maximum: it is "the worst call in this run", which is what a
  regression gate should watch, not a population percentile. Raise `--repeats` for a steadier
  tail.
- At 10,000 rows, `/v1/score:batch` spends most of its time in the standard-library JSON decode
  of a ~2 MB body, not in scoring (`core.score` at 10,000 rows is a few milliseconds). That is the
  bound a JSON API puts on a bulk endpoint; a faster parser or a binary body would move it, a
  faster model would not.
- A 2-CPU sandbox is not a production host. Treat the absolute figures as an order of magnitude
  and the ratios as the result.
