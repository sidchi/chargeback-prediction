# Conformal prediction sets

A calibrated probability says how likely a dispute is. It does not say how far to trust the
number, and it does not give you a lever with a guarantee on it. `cbp conformal` wraps the
dispute score in a *prediction set* and makes a statement that holds for any model:

> If calibration and test charges are exchangeable, at least 90% of the charges that are
> later disputed have "dispute" in their set.

```bash
uv run cbp generate --customers 20000 --days 1095
uv run cbp features
uv run cbp conformal                       # artifacts/conformal/{report.md,conformal.json,conformal.png}
uv run cbp conformal --model gbm --alpha-dispute 0.2
uv run cbp conformal --fail-on-undercoverage    # exit 1 for a scheduled job
```

Generated output for that dataset: [conformal/report.md](conformal/report.md) (logistic
regression) and [conformal/gbm/report.md](conformal/gbm/report.md). Two label gaps need a long
history, so the default 18-month dataset is too short and the command says so.

> All data is synthetic.

## Method

**Windows.** Conformal calibration needs rows the model has not seen, drawn as near the
deployment period as possible. Disputes arrive up to ~120 days after the charge, so the split
has two label gaps:

```
─── train ───┤◀ gap ▶├── calibration ──┤◀ gap ▶├──── test ────▶ time
```

The model is "trained" at the start of calibration, so training labels must be final by then;
calibration labels must be final by the start of test. Rows in a gap are dropped.

**Scores.** The nonconformity of label *k* is `1 − P(k | x)`: `p` for clean, `1 − p` for dispute.

**Thresholds, per class (Mondrian).** "Dispute" joins a charge's set when its nonconformity is
no larger than the `⌈(n₁ + 1)(1 − α)⌉`-th smallest among the *disputed* calibration rows; "clean"
likewise among the clean ones. Two consequences:

- The guarantee is per class: `P(dispute ∈ C(x) | disputed) ≥ 1 − α_dispute` and the same for
  clean. A marginal guarantee would be nearly empty at a 1-2% base rate, because a predictor
  that never includes "dispute" still covers 98% of charges.
- With `n` calibration rows in a class the expected coverage is between `1 − α` and
  `1 − α + 1/(n + 1)`. If `⌈(n + 1)(1 − α)⌉ > n` the only valid threshold is infinity, so the
  label is always included and the report flags the predictor as trivial.

**Sets as decisions.**

| set | meaning |
|---|---|
| `{clean}` | approve |
| `{dispute}` | block |
| `{clean, dispute}` | the score cannot separate the two at these levels: review |
| `{}` | neither label conforms: review |

"Dispute is in the set" is the same as `score >= cutoff` for a cutoff that comes from the
calibration window. So the useful output is not a new model; it is a **recall dial with a proof
behind it**, and a price list for turning it.

## What the report checks

1. **Coverage with intervals.** Observed coverage per class on the newest window, with Wilson
   intervals, against the target.
2. **A shuffled control.** Calibration and test rows are pooled, shuffled, and split in half at
   random. Exchangeability then holds by construction, so the guarantee must hold; if it does
   not, the code is wrong. If it holds there and fails on the real split, the data moved.
3. **The frontier.** For several α: the cutoff, observed recall, review-queue share, queue
   precision, and the *naive* cutoff a team would pick from training-set scores with no
   calibration window.
4. **Months.** Coverage per test month. A month whose interval lies wholly below target (with at
   least 20 disputes) is flagged.
5. **Dollars.** The review queue priced on the repository's cost model against approve-all and
   the expected-cost rule, with paired bootstrap intervals, and a sensitivity table over
   review cost and analyst accuracy.

## What it finds on the synthetic data

Numbers are from [conformal/report.md](conformal/report.md); intervals are 95%.

- **Disputes are covered.** With α = 0.1, 92.3% [89.9%, 94.2%] of 598 test disputes have
  "dispute" in their set; the shuffled control gives 90.9%.
- **Clean charges are not, and the control says why.** Clean coverage is 86.2% [85.8%, 86.5%]
  against 90.0% on the real split and 90.0% [89.7%, 90.4%] shuffled. Same code, same data, so
  the calibration window and the test window are not exchangeable. Clean charges score higher in
  the test window (their 90th-percentile score moved from 0.011 to 0.021), so fewer of them fall
  under the calibrated "clean" cutoff. It is the shuffled control that makes that claim
  defensible.
- **The guarantee is not free.** Catching 92% of disputes puts 73% of traffic in the queue at 1.5%
  precision. The score is a modest ranker (test PR-AUC about 0.30 on a 1.2% base rate), and a hard recall target on a 1%
  base rate is expensive. At α = 0.5 the queue is 4% of traffic with 15% precision.
- **It is not the cost-optimal policy.** Every α below 0.5 costs thousands of dollars per 1,000
  charges more than the expected-cost rule, which is amount-aware and does not try to meet any
  recall target. At α = 0.5 the difference is within noise. With a USD 1 review and a perfect
  analyst the queue wins by about USD 90 per 1,000. Conformal sets are the right tool when a
  recall commitment matters more than the last dollar (a network programme threshold, a
  regulator, an internal SLA) and the wrong one when it does not.
- **A naive cutoff is not always wrong, which is the point.** For logistic regression the
  training-set quantile happens to cover about as well as the calibrated one. For gradient
  boosting, whose in-sample scores are over-confident, a naive cutoff for 90% recall delivers
  81.6% [78.3%, 84.5%] where the calibrated one delivers 93.0% (see
  [conformal/gbm/report.md](conformal/gbm/report.md)). Conformal calibration is how you know
  which case you are in.

## Design decisions worth discussing

- **Mondrian over marginal.** At this base rate a marginal guarantee is vacuous, as above. The
  cost is a second threshold, a calibration window with enough disputes in it, and nothing else.
- **One calibration window, not cross-conformal.** Cross-validated variants (CV+, jackknife+)
  use data better, but folds drawn at random across time break the label-gap discipline the rest
  of the repository follows, and time-blocked folds give guarantees that are harder to state
  and to test. The price of a single window is a shorter training history; the report says so
  rather than hiding it.
- **Expected-value desk model.** The review queue is priced with expected costs rather than
  simulated analyst draws, so results are deterministic and bootstrappable. The analyst accuracy
  and review cost are illustrative; the sensitivity table is there so no conclusion rests on one
  guess.
- **Amount-blind sets.** Sets come from the score alone. A charge-size-aware variant (weighted
  conformal, or a per-amount-band Mondrian taxonomy) could trade a larger queue of small charges
  for a smaller one of large ones; it is not built here.
- **Time is the enemy of the guarantee.** The assumption that fails in practice is
  exchangeability, not the maths. The monthly table and `--fail-on-undercoverage` are how a
  scheduled job notices; an adaptive scheme that updates thresholds as labels mature is the
  natural next step.

## API

```python
from chargeback_prediction.conformal import ConformalPredictor

predictor = ConformalPredictor.fit(p_cal, y_cal, alpha_dispute=0.1, alpha_clean=0.1)
sets = predictor.sets(p_test)  # has_clean / has_dispute per row
sets.bands  # Band.APPROVE / BLOCK / REVIEW / EMPTY per row
sets.covers(y_test)  # did the set contain the true label?
predictor.dispute_cutoff  # score at or above which "dispute" is in the set
```

`conformal_quantile`, `conformal_split`, `review_queue_row_costs` and `run_conformal` are
exported from the same package.

## Limits

- The guarantee is marginal over calibration draws and per class. It does not say any single
  charge's set is right with 90% probability, and it says nothing about subgroups. Per-segment
  coverage is a natural extension of [docs/segments.md](segments.md).
- Everything here is synthetic. Coverage shortfalls on real traffic would have causes (seasons,
  product launches, issuer changes) that the generator does not model.
- Served sets come from `cbp registry calibrate`, which fits thresholds for an already-trained
  artifact ([registry.md](registry.md#conformal-calibration)); `cbp conformal` is the offline
  study that trains its own model. Coverage in production is tracked by
  [`cbp monitor`](monitoring.md#coverage-of-served-prediction-sets).
