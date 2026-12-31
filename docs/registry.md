# Model registry, champion/challenger and shadow scoring

`cbp train` writes `model_<kind>.joblib` into a directory, and before this change `cbp serve`
loaded whatever was there. That is fine for a demo and wrong for production: a retrain
overwrote the model in place, nothing checked the new model was better, and there was no way
back. The registry adds the three things a model release process needs:

1. **Versioned, verifiable artifacts.** Every model is copied into an immutable version with
   its SHA-256 and the fingerprint of the feature catalog it was trained against.
2. **A promotion gate priced in dollars.** A challenger replaces the champion only if a paired
   bootstrap says it saves money on traffic neither model trained on.
3. **Shadow scoring.** The service answers with the champion and scores the same traffic with
   the challenger after the response is sent, so you see how its decisions would differ long
   before the labels needed by the gate arrive.

```mermaid
flowchart LR
    train["cbp train"] --> reg["cbp registry register"]
    reg -->|first version| champ(["champion"])
    reg -->|later versions| chall(["challenger"])
    champ --> svc["cbp serve --registry"]
    chall -. shadow, after response .-> svc
    svc --> log[("shadow.jsonl")]
    log --> sr["cbp registry shadow-report"]
    labels[("matured labels")] --> gate["cbp registry promote<br/>(paired bootstrap of $ saved)"]
    gate -->|lower bound clears margin| champ
    champ -->|cbp registry rollback| champ
```

## Workflow

```bash
uv run cbp train                                     # artifacts/baseline/
uv run cbp registry register --model gbm             # v0001, the first version, becomes champion
uv run cbp registry register --model logreg          # v0002 becomes challenger
uv run cbp registry list
uv run cbp registry calibrate                        # conformal thresholds for the champion

uv run cbp serve --registry artifacts/registry       # champion answers, challenger shadows
uv run cbp registry shadow-report                    # how far apart are they on live traffic?

uv run cbp registry promote --dry-run                # would the gate pass today?
uv run cbp registry promote                          # promote if it does (exit 1 if not)
uv run cbp registry rollback                         # undo the last promotion
```

`--registry` defaults to `artifacts/registry` (or `CBP_REGISTRY`). For the service, set
`CBP_REGISTRY` (or pass `--registry`) and the champion replaces `CBP_MODELS_DIR`/`CBP_MODEL`;
shadow records go to `<registry>/shadow.jsonl` unless `CBP_SHADOW_LOG` says otherwise.

## What a version records

```
artifacts/registry/
  versions/v0002/model.joblib      byte-for-byte copy of the trained artifact
  versions/v0002/manifest.json     see below
  versions/v0002/calibrations/     0001.json, 0002.json, ... conformal thresholds, latest wins
  aliases.json                     {"champion": "v0001", "challenger": "v0002", "history": []}
  events.jsonl                     register / calibrate / challenger / promote / rollback
  shadow.jsonl                     shadow scores written by the service
```

The manifest holds the model kind, the artifact's SHA-256, the feature-spec fingerprint, the
training window (`train_end`, `cutoff`, test fraction, label gap) and the held-out metrics from
`cbp train`. `model_id` is `<kind>@<first 12 hex of the SHA-256>`, the same id `/v1/score` has
always returned, so audit trails do not change when you switch the service to the registry.

**Loading checks two things before unpickling.** The file's SHA-256 must match the manifest (a
swapped or corrupted artifact is rejected without being executed), and the manifest's feature
fingerprint must match the running code's. The fingerprint hashes the ordered feature names
and kinds plus `FEATURE_SPEC_VERSION`, which you bump when a feature's *computation* changes
under the same name. Descriptions are excluded, so editing documentation does not invalidate
models. A mismatch is a startup failure, not a stream of quietly wrong scores.

**Registering is idempotent on content.** Registering the same bytes again returns the
existing version, so a retried training job cannot create duplicates. Versions never change
after they are written. Promotion and rollback only move the `champion` pointer, and every move
lands in `events.jsonl` together with the gate result that justified it (or `"forced": true`).

## The promotion gate

```
gate window  7,053 mature charges, 163 disputes  (2025-11-23 → 2026-02-24)

            version  model                      $/1k   PR-AUC     ECE  blocked
champion    v0001    gbm@419d2d4e7646        2275.25    0.206  0.0077   0.35%
challenger  v0002    logreg@bcbce8368234     2132.92    0.297  0.0050   0.71%

saving $/1k   142.33 [-12.14, 301.00]  (95%, paired)
PR-AUC diff   +0.091 [+0.033, +0.157]
decision      REJECT: saving lower bound $-12.14/1k does not clear the $0.00/1k margin; keeping the champion
```

That is the default synthetic dataset, with gradient boosting registered first and logistic
regression second. It is a useful example because the two metrics disagree.

- **The window is traffic neither model has seen**: mature rows created at or after the later
  of the two training cutoffs. The gate filters the feature table itself, so pointing it at
  the full table is safe. Rows whose dispute window is still open are excluded, because a
  `False` there means "not yet".
- **Both models act through the same expected-cost rule**, the one `cbp evaluate` prices:
  block when `p · chargeback cost > (1 − p) · false-decline cost + action cost`. Each charge
  gets a dollar cost under each model's decision.
- **The comparison is paired.** The bootstrap resamples charges, stratified by label, and
  recomputes the per-1,000 difference on each replicate. Both models are judged on the same
  rows, which removes the shared month-to-month noise and gives a much tighter interval than
  comparing two separate intervals.
- **The decision uses the lower bound.** The challenger is promoted only if the saving's lower
  confidence bound is above `--min-savings` (default $0 per 1,000). With fewer than
  `--min-disputes` (default 30) matured disputes, the gate returns `insufficient_data` and
  changes nothing.

In the example, logistic regression ranks clearly better (the PR-AUC interval excludes zero)
and is cheaper on the point estimate, yet the gate keeps gradient boosting. The two models
disagree on fewer than 1% of decisions, and 163 disputes are not enough to show the dollar
difference is not noise. That outcome is intended. Swapping the champion has real costs: block
rates move, ops queues change size, analysts' sense of what a 0.3 means resets. So the bar is
"demonstrably better in money", not "better on the metric we happen to track". Three things
can change the verdict, and all of them are explicit and logged: more matured labels, a
different `--level`, or `--force`.

Exit codes make it schedulable: `0` when the challenger was (or, with `--dry-run`, would be)
promoted, `1` when it was rejected or the data was insufficient, `2` for usage errors.

## Conformal calibration

A version can carry thresholds for [conformal prediction sets](conformal.md). With them, the
service returns a set and a decision band next to each score, and `cbp monitor --registry`
checks that the sets still cover what they promise.

```bash
uv run cbp generate --customers 20000 --days 1095 && uv run cbp features && uv run cbp train
uv run cbp registry register
uv run cbp registry calibrate --until 2027-05-01     # later charges are left to test coverage
uv run cbp monitor --registry artifacts/registry
```

```
calibrated v0001 (logreg@9fb4811379a0): cal@973a763dd0e2
window 2027-02-01 → 2027-04-30: 228 disputed, 20,480 clean
'dispute' in the set at score >= 0.0039 (target 90%); 'clean' at score <= 0.0193 (target 90%)
```

| set | band | when |
|---|---|---|
| `["clean"]` | `approve` | score at or below the clean cutoff and below the dispute cutoff |
| `["dispute"]` | `block` | at or above the dispute cutoff and above the clean cutoff |
| `["clean", "dispute"]` | `review` | at or above the dispute cutoff and at or below the clean cutoff |
| `[]` | `review` | above the clean cutoff and below the dispute cutoff: neither conforms |

- **Only unseen, matured charges.** The window starts at the version's training date by
  default and may not reach back into training data, where scores are optimistic. Charges whose
  dispute window is still open are skipped.
- **Thresholds belong to one artifact.** Each calibration records the model's SHA-256, and
  loading it under any other version is an `IntegrityError`.
- **Recalibrating appends.** Earlier files stay, so the `calibration_id` logged with a past
  decision still resolves to its thresholds. The service picks up the newest one on restart.
- **A new champion needs its own.** `promote` and `rollback` say so when the incoming champion
  has none; until then it serves `null` sets rather than another model's thresholds.

## Shadow scoring

```
gbm@419d2d4e7646 (champion) vs logreg@bcbce8368234 (challenger)
  rows                 15,984
  mean |Δp|            0.0128
  p99 |Δp|             0.2146
  rank correlation     0.501
  would block          0.46% → 0.86%
  decisions that flip  0.61%
```

That is the same pair after the service scored every charge after the cutoff. The gate needs
matured labels, which arrive 30 to 120 days after the charge. Shadow scoring answers the
questions that can't wait that long. Does the challenger load and score in production? How far
do its probabilities move from the champion's? How many decisions would actually flip? A rank
correlation of 0.5 means the two models order the long tail of low-risk traffic very
differently. Only 0.61% of decisions flip, though, so the risk of promoting is small and the
gate's caution costs little.

- **Off the request path.** `/v1/score` computes and returns the champion's scores; the
  challenger runs as a FastAPI background task after the response is sent. The caller never
  sees challenger scores and pays no latency for them.
- **Cannot fail a request.** A challenger exception is logged and counted; `GET /v1/model`
  reports `shadow.records_written` and `shadow.failures` so a broken challenger is visible on a
  dashboard rather than in a customer's error rate.
- **Fails fast at startup.** A challenger whose artifact fails its hash or feature-spec check
  stops the service from starting, the same as a broken champion. It could not be promoted
  anyway, and finding out at deploy time is cheaper than finding out at promotion time.
- **Records carry the amount.** `shadow-report` re-applies the expected-cost rule to both
  scores, so "decisions that flip" is measured in the same terms as the gate.
- `/v1/explain` is not shadowed: it serves one transaction to a human and the challenger
  could not be shown to them anyway.

## Trade-offs and what production would change

- **A file-backed registry, single writer.** Atomic renames keep readers safe, but two
  concurrent `promote` runs would race. Run promotions from one scheduled job, or move the
  aliases into a database row with a compare-and-set (MLflow, SageMaker Model Registry and
  Vertex AI Model Registry all provide this). The on-disk layout maps onto any of them.
- **The service reads the registry at startup.** A promotion takes effect on the next deploy
  or restart, which makes it an explicit, reviewable event. Hot-reloading on an alias change
  is easy to add, and harder to reason about during an incident.
- **JSONL shadow log.** It stands in for a log pipeline or a queue. The record shape is the
  contract, and `read_shadow_log`/`summarize_shadow` don't care where the lines came from.
- **Gate on dollars, report PR-AUC.** A better-ranking but worse-calibrated challenger can
  lose money under a fixed decision rule; the cost comparison catches that, PR-AUC does not.
  The cost model's defaults are illustrative; set your own unit economics before trusting the
  gate's verdict.
- **Calibration is not part of the promotion gate.** The gate compares the cost rule on
  probabilities, which thresholds do not change. Requiring a calibration to promote would block
  an urgent model fix on having enough post-training disputes.
- **Pickle is still pickle.** The hash check proves the artifact is the one that was
  registered, not that whoever registered it was trustworthy. Only load registries you control.
