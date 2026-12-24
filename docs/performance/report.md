# Scoring performance

Synthetic data, `logreg` model trained in-process, 37,097 approved charges. Measured on Linux x86_64 (2 CPUs), Python 3.12.3, numpy 2.5.5. 40 timed calls per case after 3 warm-up calls; the HTTP cases run the FastAPI app in-process, so they include request parsing, validation, scoring and response encoding but not the network. Absolute numbers depend on the machine; the ratios are what carry over.

## Batch feature pipeline

| engine | median | rows/s |
|---|---:|---:|
| reference (`build_features`) | 1,331 ms | 27,877 |
| vectorised (`build_feature_frame`) | 239 ms | 155,090 |

The vectorised pipeline is **5.6x** faster; the two matrices differ by at most 2.8e-14.

## Scoring latency

| case | rows | p50 | p90 | p99 | max | rows/s (p50) | p99 budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| `core.score` | 1 | 0.41 ms | 0.53 ms | 1.25 ms | 1.30 ms | 2,426 | 25 ms |
| `core.score` | 100 | 0.41 ms | 2.30 ms | 2.76 ms | 2.79 ms | 241,096 | - |
| `core.score` | 1,000 | 0.93 ms | 1.05 ms | 3.76 ms | 5.42 ms | 1,070,906 | 50 ms |
| `core.score` | 10,000 | 4.30 ms | 4.89 ms | 5.07 ms | 5.07 ms | 2,325,927 | 150 ms |
| `http.score` | 1 | 5.10 ms | 6.39 ms | 6.85 ms | 6.88 ms | 196 | 100 ms |
| `http.score_batch` | 1 | 6.07 ms | 7.26 ms | 8.89 ms | 9.34 ms | 165 | 100 ms |
| `http.score` | 100 | 8.77 ms | 10.93 ms | 11.83 ms | 11.98 ms | 11,405 | 250 ms |
| `http.score_batch` | 100 | 5.62 ms | 6.33 ms | 7.83 ms | 7.98 ms | 17,785 | 200 ms |
| `http.score` | 1,000 | 37.32 ms | 42.05 ms | 194.15 ms | 207.08 ms | 26,793 | 1000 ms |
| `http.score_batch` | 1,000 | 12.56 ms | 13.56 ms | 112.59 ms | 174.74 ms | 79,611 | 400 ms |
| `http.score_batch` | 10,000 | 85.88 ms | 95.38 ms | 163.42 ms | 203.41 ms | 116,447 | 1500 ms |

## `/v1/score:batch` vs. `/v1/score`

| rows | `:batch` p50 | `/v1/score` p50 | `:batch` is faster by |
|---:|---:|---:|---:|
| 1 | 6.07 ms | 5.10 ms | 0.8x |
| 100 | 5.62 ms | 8.77 ms | 1.6x |
| 1,000 | 12.56 ms | 37.32 ms | 3.0x |

## Budget

Every budget was met.
