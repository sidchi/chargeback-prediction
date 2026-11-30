# Walk-forward backtest and retraining cadence

`cbp evaluate` scores one model on one test window. That says whether the model is good. It
doesn't say whether the model will still be good in four months, or how often to retrain it.
`cbp backtest` answers both by replaying history as a series of training dates. At each date
the model sees only the labels that had arrived by then.

```bash
# The default dataset (18 months) leaves room for only four test windows. Use a longer history:
uv run cbp generate --out data/long --start 2023-01-01 --days 1095 --customers 20000
uv run cbp features --data data/long --out data/features-long.csv
uv run cbp backtest --features data/features-long.csv            # logreg, writes artifacts/backtest/
uv run cbp backtest --features data/features-long.csv --model gbm --train-window-days 365
uv run cbp backtest --features data/features-long.csv --cadence 30 --cadence never --retrain-cost 0
```

The generated report for that history is [backtest/report.md](backtest/report.md)
(machine-readable: [backtest/backtest.json](backtest/backtest.json)).

> All data is synthetic.

## Rolling origins with a label gap

```
origin o₀            o₁            o₂            o₃
  │ train ├─ gap ─┤[ test₀ )
  │ train ──────── ├─ gap ─┤[ test₁ )
  │ train ────────────────── ├─ gap ─┤[ test₂ )
```

- **Origins** (training dates) are `step_days` apart (default 30). The first one comes after
  `min_train_days` of history (default 180) plus the label gap. The early months of a synthetic
  history are a cold start: every subscription is new and no renewals have happened yet.
- **Training data** at origin `o` is every charge created before `o − 120 days`. Visa and
  Mastercard give cardholders about 120 days to dispute, so all of those labels were final on
  day `o`. Charges inside the gap are left out because their disputes hadn't arrived yet, not
  because they don't matter. Training on them would leak the future. This is the same rule as
  the single split in `cbp train`, applied at every origin.
- **Training window**: expanding (all history) by default. `--train-window-days N` switches to
  a sliding window over the latest N days.
- **Test window**: the 30 days from `o`, scored only on charges whose dispute window has
  closed. Windows with fewer than 500 such charges are skipped.

## Cadences share models

A cadence decides which origin's model serves each test window:

| Window | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| monthly (30 d) | o₀ | o₁ | o₂ | o₃ | o₄ | o₅ | o₆ |
| quarterly (90 d) | o₀ | o₀ | o₀ | o₃ | o₃ | o₃ | o₆ |
| half-yearly (180 d) | o₀ | o₀ | o₀ | o₀ | o₀ | o₀ | o₆ |
| never | o₀ | o₀ | o₀ | o₀ | o₀ | o₀ | o₀ |

The backtest fits each origin's model once and scores each (origin, window) pair once, then
reuses them across cadences. So comparing four cadences costs no more training than running
the monthly one. It also means two cadences serve *identical* models in many windows, so their
results are strongly correlated. The comparison has to be paired.

## Pricing a cadence

Each window is priced with the `cbp evaluate` cost model: the expected-cost blocking rule
against approving everything. Savings are summed over all windows, and each model trained is
charged `--retrain-cost` (default $150, illustrative: compute, a validation run and a sign-off).

- **Paired bootstrap.** The quantity compared is *net saving per 1,000 charges minus the best
  cadence's*. Both cadences are priced on the same charges, so the bootstrap resamples per-charge
  cost differences, stratified by window so that each window keeps its size. The retraining-cost
  difference is a constant shift. Unpaired intervals here would be several times too wide.
- **Break-even retrain cost.** For each pair of adjacent cadences, the extra gross saving
  divided by the extra retrains is the retrain cost at which retraining more often stops paying.
  Savings grow with traffic while a retrain costs about the same at any volume, so the report
  also rescales the break-even to 1M charges a month. That works whatever your own retrain cost
  is: compare it with the break-even.

## The recommendation rule

The recommendation is the **least frequent** cadence that:

1. **Has no staleness alerts.** A staleness alert is a window where the calibration test alerts
   (`|z| ≥ 3`, the same observed-vs-expected count test as `cbp monitor`) and the most
   frequently retrained model's test does not. Alerts the freshest model shares are events in
   the data that no schedule could have prevented, so they don't count against a cadence.
2. **Is not demonstrably worse than the best eligible cadence**: the upper end of its paired
   95% interval reaches zero.

Why calibration is a hard gate and dollars a soft one:

- The expected-cost rule multiplies the probability by dollar amounts. A model whose 3% means
  5% is blocking at the wrong threshold. It may still make money at today's unit economics, but
  it is no longer the policy that was designed, and a change in fees or margins will show it.
- A calibration alert is a specific, significant failure (|z| ≥ 3 has a false-alarm rate of
  about 0.3% per window). A few dollars per 1,000 charges inside a bootstrap interval that
  crosses zero is noise.
- Picking the least frequent adequate cadence is deliberate. Every retrain is a deployment with
  its own risks (a bad backfill, a silent label bug, an unreviewed shift in who gets blocked),
  so a more frequent cadence has to earn its place with a measurable saving.

## What it finds on the synthetic history

Three years, 20,000 customers, 23 test windows (Oct 2023 – Sep 2025), logistic regression:

| Cadence | Models | PR-AUC | Staleness alerts | Net saved / 1k | vs. best (95% CI) |
|---|---|---|---|---|---|
| monthly | 23 | 0.302 | 0 | $154 | −$17 [−$22, −$12] |
| **quarterly** ✅ | 8 | 0.300 | 0 | $171 | best |
| half-yearly | 4 | 0.300 | 2 | $168 | −$3 [−$9, +$3] |
| never | 1 | 0.286 | 3 | $181 | +$10 [−$5, +$26] |

- **Ranking barely decays; calibration does.** The frozen logistic model keeps almost all of
  its PR-AUC across two years (0.286 vs. 0.302), but its calibration drifts as the subscriber
  base ages: it over-predicts, and alerts in three windows where a fresh model doesn't. Its
  point-estimate saving is the highest, yet the interval crosses zero. This is the case the
  calibration gate exists for.
- **Monthly retraining buys nothing measurable.** Its gross saving is *lower* than quarterly's
  (break-even retrain cost is negative), so the extra 15 retrains are pure cost.
- **Quarterly vs. half-yearly** is $3 per 1k apart, within noise. Half-yearly is ruled out
  because its calibration slipped in two windows that the quarterly model handled. At this
  merchant's volume (~6,500 charges a month) quarterly pays for itself if a retrain costs under
  $245. At 1M charges a month the break-even is about $38k.
- **One window alerts for every cadence** (Dec 2023, z between +6.6 and +8.6). It is the first
  wave of annual-plan renewals, and annual renewals by forgetful subscribers are disputed far
  more often than monthly ones. No training window before it contained an annual renewal, so no
  retraining schedule could have predicted it. The staleness rule doesn't hold it against any
  cadence. In production it is the kind of event that should prompt a one-off retrain once
  its labels arrive. It is also an argument for an explicit annual-renewal feature, because a
  linear model can't build that interaction from `plan_is_annual` and `is_renewal` on its own.
- **Trees age faster.** The same history with `--model gbm`: the frozen gradient-boosted model
  falls from 0.305 to 0.202 PR-AUC and saves $38 per 1k less than the best cadence
  [−$54, −$22]. Half-yearly is enough there (within $3 [−$10, +$3] of quarterly). A plausible
  reading: the trees split on tenure features (`subscription_age_days`,
  `prior_approved_renewals`) at values that stop meaning the same thing as the book matures,
  which is the drift `cbp monitor` flags. The linear model's smoother log-odds degrade more
  gracefully.
- **A sliding 365-day window** (`--train-window-days 365`) gives the same ranking of cadences
  and recommends quarterly as well.

Different seeds move these numbers by a few dollars per 1k. That is why the comparison carries
intervals and why the recommendation prefers the least frequent adequate cadence. The default
18-month dataset gives only four scored windows; the report flags that with a caveat rather than
pretending to decide.

## Limits

- **One history, one regime.** A backtest can only price changes that occurred in its history.
  A new fraud pattern, a pricing change or a new market resets the clock. `cbp monitor` covers
  that between retrains.
- **Retraining is modelled as instantaneous and free of mistakes.** The fixed retrain cost
  stands in for the risk of a bad deploy. A champion/challenger gate (roadmap item 13) is the
  real mitigation, and it changes the trade-off: a cheaper, safer retrain moves the break-even
  towards more frequent cadences.
- **Hyper-parameters are fixed across origins.** Re-tuning at each origin would be more
  realistic and slower. The baselines were deliberately not tuned.
