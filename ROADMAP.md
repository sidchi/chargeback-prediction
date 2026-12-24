# Roadmap — chargeback-prediction
ML + LLM pipeline that scores card transactions for dispute risk and explains each score. All data is synthetic. No real cardholder or employer data, ever. The one exception, added at Sid's request, is an opt-in benchmark on the public Kaggle "Predict Chargeback Frauds" dataset: it is downloaded by the user, never committed, and only aggregate results are published. Each item is one PR. The daily pipeline takes the first unchecked item.
- [x] 1. Scaffold: Python 3.12, uv/poetry, ruff, pytest, GitHub Actions CI, README with problem statement and architecture sketch
- [x] 2. Synthetic data generator: transactions, subscriptions, customers, and disputes with realistic reason codes (Visa 10.4, 13.1, 13.2; Mastercard 4837, 4853) and fraud/friendly-fraud patterns
- [x] 3. Feature pipeline: velocity, account age, card-on-file updates, retry history, geo/BIN mismatch, prior disputes; documented feature table
- [x] 4. Baseline model: logistic regression + gradient boosting, time-based train/test split, PR-AUC, precision@k, calibration plot
- [x] 5. Explainability: SHAP values per prediction, top-factor summary per transaction
- [x] 6. LLM reasoning layer: turn features + SHAP + reason code into a human-readable risk rationale and a suggested representment strategy (provider-agnostic interface, mock for tests)
- [x] 7. Representment evidence assembler: given a dispute, gather the relevant evidence fields per reason code and produce a draft response packet
- [x] 8. FastAPI service: /score and /explain endpoints, Pydantic schemas, OpenAPI docs, Dockerfile
- [x] 9. Evaluation report: model card, cost-weighted metrics (chargeback fees vs. false declines), notebook with charts
- [x] 10. Polish: architecture diagram, README walkthrough, demo GIF or recorded CLI run, tagged v1.0 release

## Phase 2

v1.0 scores, explains and argues disputes on one static snapshot. Phase 2 makes the pipeline behave like a production system: it notices when the world moves, retrains safely, serves the same features it trained on, and turns scores into decisions with a measured payoff.
- [x] 11. Monitoring: score and per-feature PSI against the training window (with a sampling-noise floor), label-delayed calibration as an observed-vs-expected dispute z-test on matured rows only, `cbp monitor` report and `--fail-on` exit code for scheduled jobs
- [x] 12. Walk-forward backtest: rolling-origin retraining with the label gap at each origin, metric and calibration stability over time, a data-backed retraining cadence (monthly vs. quarterly) priced with the cost model
- [x] 13. Model registry + champion/challenger: versioned artifacts with content hash and feature-spec fingerprint, a promotion gate on paired-bootstrap savings, `/v1/score` serving the champion while shadow-scoring the challenger
- [x] 14. Online feature computation: incremental per-customer state that computes the 30 features event by event, a parity test against the batch pipeline (training/serving skew), and a `/v1/score` variant that accepts a raw authorization instead of a feature vector
- [x] 15. Pre-billing intervention policy: choose retry, reminder email, step-up (3DS) or skip per renewal from the score and per-action costs and effects; evaluate the policy offline on synthetic counterfactual outcomes (`cbp intervene`; "retry" is the default action: charge with the standard soft-decline retry schedule)
- [x] 16. Dispute-ratio early warning: monthly forecast of the network dispute ratio with intervals from the scores of charges still inside their dispute window, alerts before the Visa VAMP (which replaced VDMP in 2025) / Mastercard ECM thresholds are crossed (`cbp early-warning`)
- [x] 17. Representment win-rate model: synthetic representment outcomes in the generator, a model of win probability from reason code and packet evidence, and fight/accept decisions by expected recovery net of fees
- [x] 18. Segment robustness: PR-AUC, calibration and cost by network, BIN country, plan and tenure with bootstrap intervals; worst-segment section in the model card and per-segment checks in `cbp monitor`
- [x] 19. Scoring performance: vectorised batch feature pipeline and a `/v1/score:batch` endpoint, latency benchmark (p50/p99) with a budget enforced in CI
- [x] 20. Public-data benchmark (taken out of order at Sid's request): `cbp benchmark` on the Kaggle "Predict Chargeback Frauds" dataset (downloaded by the user, not redistributed): loader that pseudonymises cards on read, point-in-time card-velocity features, leakage-safe out-of-fold BIN risk, the baseline models against an amount-only model with bootstrap intervals and cost-weighted decisions, an aggregates-only report, and a write-up of what transfers from the synthetic data

## Phase 3

Phase 2 made the pipeline behave like a production system. Phase 3 puts uncertainty and accountability around its decisions: how far to trust a score, how to keep that trust as the data moves, how to run the review desk the scores feed, and how to prove a result can be reproduced.
- [x] 21. Conformal prediction sets: class-conditional split-conformal sets over the dispute score with a calibration window and label gaps, a shuffled control, recall-vs-queue-size frontier priced on the cost model, coverage by month, and `cbp conformal` with an undercoverage exit code
- [ ] 22. Serve the sets: registry versions store the conformal thresholds and calibration window, `/v1/score` returns the set and decision band next to the score, and `cbp monitor` tracks coverage as labels mature
- [ ] 23. Adaptive conformal under drift: rolling recalibration and adaptive miss-rate updates (ACI) as dispute labels mature, backtested against the static calibration window on the walk-forward origins
- [ ] 24. Review-desk capacity: simulate an analyst queue with arrivals, service times, representment and 3DS deadlines, and choose the queue cutoff that maximises value under a daily capacity limit
- [ ] 25. Amount-aware sets: a per-amount-band (Mondrian) taxonomy or weighted conformal so recall guarantees hold on dollars as well as counts, compared on queue size and cost
- [ ] 26. Decision audit across segments: block and review rates, false-decline cost and recall by network, BIN country, plan and tenure with intervals, so a policy that is fine in aggregate and bad for one slice is caught
- [ ] 27. Reproducibility and provenance: every command writes a run manifest (data and config hashes, feature-spec fingerprint, package versions, seeds), and `cbp verify` re-runs a recorded result and diffs it
