# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). The public API is the `cbp` command line, the HTTP
service contract (`/v1/*`) and the documented Python modules.

## [Unreleased]

### Added

- **`cbp adaptive`**: walk-forward backtest of static, rolling, ACI and rolling+ACI conformal
  calibration with 120-day delayed labels: coverage per class and window, review-queue share and
  cost with paired intervals, and a step-size sensitivity table. See `docs/adaptive.md`.
- **Served prediction sets**: `cbp registry calibrate` fits conformal thresholds for a model
  version on matured charges it did not train on and stores them with the version, bound to the
  artifact hash and append-only. `/v1/score`, `/v1/score:batch` and `/v1/score/authorization`
  return the prediction set and an `approve` / `block` / `review` band with a `calibration_id`;
  the fields are `null` without a calibration. `cbp monitor --registry` tracks per-class
  coverage on matured post-calibration traffic, with a test that allows for calibration-set
  noise, and counts it towards `--fail-on`.
- **`cbp conformal`**: class-conditional (Mondrian) split-conformal prediction sets over the
  dispute score, with a proven dispute-recall level that holds for any model when calibration
  and test charges are exchangeable. Data is split in time order into train, calibration and
  test with a label gap before each later window. The report gives coverage with Wilson
  intervals, a shuffled control that separates a bug from distribution shift, the cutoff, queue
  size, precision and dollar cost of each recall level against the expected-cost rule, and
  coverage by test month. `--fail-on-undercoverage` gives scheduled jobs an exit code. See
  `docs/conformal.md`.
- **Scoring performance**: a vectorised batch feature pipeline (`build_feature_frame`, about 5-7x
  faster than the reference `build_features` on 37,000 charges, and checked against it row for
  row), `POST /v1/score:batch` for up to 50,000 transactions per request as a feature table with
  numpy validation and columnar responses (about 2-3x cheaper per row than `/v1/score`), and
  `cbp bench`: p50/p90/p99 latency for features, the scorer and both endpoints, checked against
  `perf/budget.toml` (ratio limits plus loose absolute p99 limits) in a new CI job.
  `cbp features` now uses the vectorised pipeline by default (`--engine reference` keeps the
  old one). See `docs/performance.md`.
- **Segment robustness**: `cbp evaluate --data` reports PR-AUC, lift, calibration and the
  expected-cost saving by network, BIN country, plan and account tenure, with bootstrap
  intervals and Holm-corrected exact calibration tests, and adds a worst-segments section to
  the model card. `cbp monitor --data` adds per-segment calibration checks that count towards
  `--fail-on`. See `docs/segments.md`.
- **`cbp winrate`**: predicts the chance of winning a representment from the evidence in the
  response packet and fights only the disputes where expected recovery beats the cost of
  fighting (the break-even depends on the amount). Rulings are synthetic, drawn in a separate
  seeded pass so existing datasets are unchanged, from a hidden model that includes things the
  win-rate model cannot see. The model is fitted on fights decided before a time-split cutoff;
  the report checks the selection assumption (missing at random given the packet), scores
  probabilities against every dispute's potential outcome, and prices six policies in dollars
  with paired bootstrap intervals. See `docs/winrate.md`.
- **`cbp early-warning`**: forecasts the monthly dispute count and ratio for Visa VAMP and
  Mastercard ECM/HECM from the scores of charges still inside their dispute window, the
  charge-to-dispute delay distribution and the expected volume still to come. Intervals include
  correlated model error, a self-correction from disputes arriving on recent charges, and the
  networks' different numerators and denominators. A month-by-month backtest compares it with
  carrying last month's ratio forward, and `--fail-on` gives scheduled jobs an exit code. See
  `docs/early-warning.md`.
- **`cbp intervene`**: a pre-billing intervention policy that picks charge, reminder email,
  3DS step-up or skip for each renewal by expected cost, from the calibrated score, the amount,
  per-action fees and effects, and the fraud/consumer mix of disputes by score bin. With only
  charge and skip it is exactly the `cbp evaluate` block rule. It is evaluated on synthetic
  counterfactual outcomes drawn from each customer's hidden dispute driver, with common random
  numbers so policy comparisons are paired, against charge-or-skip and perfect foresight. The
  report adds a per-price calibration check (and a caveat when a plan never renewed in the
  training window) and replays the same decisions in worlds where the assumed effects are
  wrong. See `docs/intervention.md`.
- **Online features**: `OnlineFeatureStore` computes the 30 features for one authorization from
  incremental per-customer state (sliding windows that evict on write, O(1) tallies), and the
  batch pipeline and the store now share one formula (`features/vector.py`). `cbp features
  --check-online` replays a dataset event by event and fails if any approved charge's online
  features differ from its batch row. The Docker build runs it. See `docs/online-features.md`.
- **`POST /v1/score/authorization`**: scores a raw authorization, computing its features from
  the online store and returning them with the score. **`POST /v1/events`** keeps the store
  current with sign-ups, subscription starts and cancel requests, attempt outcomes, card
  updates and disputes. Enabled with `cbp serve --events` or `CBP_EVENTS`; `GET /v1/model`
  reports the store's size. The Docker image enables both.

- **`cbp registry`**: a model registry with champion/challenger promotion. `register` copies a
  `cbp train` model into an immutable version with its SHA-256, feature-spec fingerprint and
  training window. Registering the same bytes twice returns the same version. `promote` scores
  champion and challenger on matured traffic after both training cutoffs, and promotes only if
  the lower bound of a paired, label-stratified bootstrap of the expected-cost saving clears a
  margin. It exits 1 otherwise, so a scheduled job can branch on it. `rollback` restores the
  previous champion, and every alias move is written to an append-only audit log with its gate
  result. Loading refuses an artifact whose hash or feature fingerprint does not match.
  See `docs/registry.md`.
- **Shadow scoring**: `cbp serve --registry` (or `CBP_REGISTRY`) serves the champion and scores
  each `/v1/score` batch with the challenger after the response is sent. A challenger failure
  never fails a request. Records go to a JSONL log, `cbp registry shadow-report` summarises
  score drift and flipped decisions, and `GET /v1/model` reports the challenger with its
  record and failure counts.
- `FEATURE_SPEC_VERSION`: bump it when a feature's computation changes under the same name, so
  models trained on the old definition stop loading.
- `metrics.json` from `cbp train` now records the split's `test_fraction`.

- **`cbp benchmark`**: the baseline models on the public Kaggle "Predict Chargeback Frauds"
  dataset (real, truncated card transactions; downloaded by the user, never committed).
  Card numbers are pseudonymised as they are read. Features are point-in-time card velocity
  plus an out-of-fold issuer chargeback rate. The models are compared with an amount-only
  baseline using bootstrap intervals and cost-weighted decisions, with an optional label gap.
  Reports hold aggregates only. See `docs/benchmark.md` and `docs/benchmark/report.md`.

- **`cbp backtest`**: walk-forward (rolling-origin) backtest. Models are retrained at every
  origin on labels that were final by then. Retraining cadences (monthly, quarterly,
  half-yearly, never) share fitted models and are compared on PR-AUC, calibration and dollars
  net of retraining, with a paired, window-stratified bootstrap and a break-even retrain cost.
  It recommends the least frequent cadence with no staleness alerts that is not demonstrably
  worse than the best. See `docs/backtest.md` and the generated `docs/backtest/report.md`.
- `evaluation.row_costs`: per-charge cost of a set of block decisions, for paired comparisons.
- **`cbp monitor`**: production monitoring on two clocks. Score and per-feature PSI against
  the training window, with a noise floor, are available as soon as traffic arrives. An
  observed-vs-expected dispute z-test runs on matured labels only. `--fail-on` gives scheduled
  jobs an exit code. See `docs/monitoring.md` and the generated `docs/monitoring/report.md`.
- Roadmap Phase 2.

## [1.0.0] - 2026-11-25

First stable release: a complete, synthetic-data pipeline from raw billing events to a scored,
explained and argued (or conceded) dispute.

### Added

- **`cbp demo`**: runs the whole pipeline on a fresh dataset and narrates each step; `--record`
  writes an asciinema cast, a looping animated SVG and a transcript (`docs/demo/`). A test
  regenerates the recording so it can't drift from the code.
- **Architecture doc** (`docs/architecture.md`): component and request-path diagrams, what each
  stage owns, the cross-module invariants and the tests that enforce them.
- **Release workflow**: a `v*` tag is checked against the package version, the full suite runs,
  and a GitHub release is published with the wheel, sdist and this changelog's notes.
- README walkthrough from quick start to dispute response, and a documentation index.
- Scoring service: FastAPI `/v1/score` and `/v1/explain` with strict, catalog-pinned schemas,
  model ids on every response, OpenAPI docs and a self-contained Docker image (#8).
- Evaluation report: cost-weighted decisions (chargebacks vs. false declines), stratified and
  paired bootstrap intervals, a model card and a notebook with charts (#9).
- Representment evidence assembler: per-reason-code exhibits built point in time, readiness
  verdicts and draft response packets (#7).
- LLM reasoning layer: playbook-bounded strategy, validated LLM rationale with retry and a
  deterministic fallback, provider-agnostic client with an offline mock (#6).
- Explainability: exact interventional SHAP for the linear and tree models, top-factor
  summaries and single-feature dominance warnings (#5).
- Baseline models: logistic regression and gradient boosting on a label-aware time split,
  PR-AUC, precision@k and calibration, metrics implemented in NumPy (#4).
- Point-in-time feature pipeline with 30 documented features and explicit label censoring (#3).
- Seeded synthetic data generator: customers, subscriptions, retries, account-updater events
  and disputes under Visa 10.4/13.1/13.2 and Mastercard 4837/4853 (#2).
- Project scaffold: uv, ruff, strict mypy, pytest with coverage, GitHub Actions CI (#1).

[1.0.0]: https://github.com/sidchi/chargeback-prediction/releases/tag/v1.0.0
