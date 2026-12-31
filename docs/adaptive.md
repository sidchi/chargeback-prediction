# Adaptive conformal calibration under drift

[`cbp conformal`](conformal.md) showed that clean-charge coverage slips when traffic moves away
from the calibration window. `cbp adaptive` asks what to do about it, using only information a
scheduled job would have had: it replays history window by window and compares four ways of
choosing the thresholds.

```bash
uv run cbp generate --customers 20000 --days 1095
uv run cbp features
uv run cbp adaptive                          # artifacts/adaptive/{report.md,adaptive.json,adaptive.png}
uv run cbp adaptive --model gbm --gamma 0.05
```

Generated output: [adaptive/report.md](adaptive/report.md) (logistic regression) and
[adaptive/gbm/report.md](adaptive/gbm/report.md).

> All data is synthetic.

## Method

```
─ train ─┤◀ gap ▶├─ calibration ─┤◀ gap ▶├ window 0 │ window 1 │ ... ▶ time
                                          first origin
```

One model is trained and frozen, so differences come from the thresholds alone. At each origin
`o`, a scheme may use labels of charges created before `o − 120 days` and nothing newer. A test
flips every younger label and checks that the thresholds do not change.

| scheme | what moves |
|---|---|
| `static` | nothing |
| `rolling` | the calibration window: the newest 90 days of matured charges |
| `aci` | the miss rate: `α_t = α_{t-1} + γ · (α − err_t)`, per class |
| `rolling+aci` | both |

`err_t` is the miss share among charges whose labels matured since the last update, judged
against the sets **as they were issued**. All four are identical at the first origin.

## What it finds on the synthetic data

**Logistic regression drifts steadily on clean charges.** Static clean coverage falls from
85.6% in the first window to 75.1% in the last. Rolling calibration holds it at 86-89%, and
rolling+ACI does slightly better (87.7% overall against 80.9% static). Neither reaches 90%: the
newest usable label is four months old, so a steady trend is always four months ahead.

**Rolling can hurt the rarer class.** A dispute threshold is a 10% quantile of only a couple of
hundred disputes. In late 2026 the rolling dispute cutoff rose, the queue shrank and dispute
coverage fell to 65% for one window, while static stayed at 90% or above. Static over-covered
disputes (96.5%) by queueing 98.8% of traffic, which is not a useful policy either: this model
cannot separate the classes well enough for two 90% guarantees at once.

**Gradient boosting tells a different story.** It separates better (queue 65% static) and
drifts less. Static dispute coverage dips to 75.7%; rolling keeps the worst window at 84.5%,
at the price of a queue of 74% and about USD 555 more per 1,000 charges. Clean coverage is
unchanged.

**ACI at the default step is slow.** With a 120-day delay the first five windows get no
feedback, leaving 11 updates. A larger step (γ = 0.2) does better on several columns, but the
default was fixed before looking, and picking γ from the sensitivity table would be tuning on
the test windows.

So no scheme wins outright. A sensible production rule would be: monitor per-class coverage
(`cbp monitor`), use rolling calibration when the drift is steady and the calibration window
holds enough disputes, and retrain the model ([backtest.md](backtest.md)) when recalibration
cannot close the gap.

## Design decisions worth discussing

- **Delayed feedback.** Disputes arrive late. Using early-filed disputes would add positives
  without their matching negatives and bias `err_t`, so only fully matured charges count.
- **One ACI step per origin, not per charge.** Clean charges outnumber disputes about eighty to
  one; a per-charge step would move the clean threshold far faster than the dispute one. The
  cost is a slower response than textbook per-observation ACI.
- **Unclipped α.** At or below 0 every label is included; at or above 1 none is. Clipping would
  break ACI's long-run error bound.
- **What is guaranteed.** Static and rolling rely on exchangeability. ACI bounds the long-run
  average miss rate under any drift, but says nothing about one window, and the bound is loose
  over 16 windows.
- **Frozen model.** Retraining and recalibrating together is what production would do; keeping
  them apart shows which one is doing the work.

## Limits

- Not wired into serving: `/v1/score` still uses the stored calibration from
  `cbp registry calibrate`. A scheduled recalibration job that registers new thresholds would be
  the way to deploy `rolling`.
- The cost comparison uses the illustrative review desk of `cbp conformal`.
- One synthetic history and one seed; the ranking of schemes should not be read as general.
