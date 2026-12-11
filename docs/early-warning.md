# Dispute-ratio early warning

`cbp early-warning` forecasts the monthly dispute ratio each card network will count against the
merchant, and warns before a monitoring programme's threshold is reached.

```bash
uv run cbp generate --customers 60000 --days 1095     # the count floors need volume
uv run cbp early-warning                              # forecast + backtest
uv run cbp early-warning --no-backtest --fail-on alert          # scheduled job
uv run cbp early-warning --threshold visa_vamp=220:1500         # another region's line
```

The committed report ([early-warning/report.md](early-warning/report.md), machine-readable
[early_warning.json](early-warning/early_warning.json)) uses the dataset above with
`--as-of 2027-12-01`.

> All data is synthetic. Thresholds are public summaries, not authoritative network rules.

## What the networks count

| Programme | Numerator (month the item **arrives**) | Denominator | Identified at |
|---|---|---|---|
| Visa VAMP, Excessive Merchant | disputes (TC15) + fraud reports (TC40) | settled transactions, same month | ≥ 150 bps **and** ≥ 1,500 items |
| Mastercard ECM | first chargebacks | transactions, **previous** month | ≥ 150 bps **and** ≥ 100 |
| Mastercard HECM | first chargebacks | transactions, previous month | ≥ 300 bps **and** ≥ 300 |

VAMP replaced the Visa Dispute Monitoring Program (VDMP) and the Visa Fraud Monitoring Program
in 2025. The 150 bps line applies to AP, Canada, the EU and the US from 1 April 2026. See
[Visa's fact sheet](https://corporate.visa.com/content/dam/VCOM/corporate/visa-perspectives/security-and-trust/documents/visa-acquirer-monitoring-program-fact-sheet-2025.pdf)
and confirm current terms with your acquirer. Mastercard has further changes announced to its
programmes; `--threshold` overrides any line.

## How the forecast is built

A dispute counts in the month it arrives, 3–120 days after the charge. So much of the next two
months is already decided by charges that exist today, and each has a score.

For month *M*, as of day *t*:

1. **Arrived.** Disputes already filed in *M*.
2. **Booked.** For each charge not yet disputed, with score `p` and age `a`, the chance its
   dispute arrives between ages `a₁` and `a₂` (the edges of *M*):
   `p (F(a₂) − F(a₁)) / (1 − p F(a))`, where `F` is the delay distribution. A charge that has
   gone 90 days without a dispute is much safer than its original score says.
3. **Not yet booked.** Future charges at the last 90 days' daily volume and mean score.

Two details matter more than the model:

* **No peeking, and no truncation bias.** The model and `F` are fitted only on charges whose
  120-day window had closed on day *t*. Fitting `F` on all disputes seen so far would make it
  look faster than it is, because recent charges can only have produced quick disputes.
* **Correlated error.** If each charge were independent, intervals on thousands of charges would
  be tiny and wrong. When a model misses, it misses everything at once. The simulation draws one
  multiplier per scenario: a Gamma posterior from disputes arrived vs. expected on charges the
  model did not train on, widened by how much that ratio differs between 30-day cohorts beyond
  Poisson noise.

**Statuses.** `alert`: identification is more likely than not. `warn`: at least a 10 % chance,
or more likely than not to pass 80 % of both thresholds. `--fail-on` turns them into exit codes.

## What the backtest says

25 month-start origins on the committed dataset (numbers in the report):

* **Against persistence** (last complete month carried forward), the forecast's ratio error is
  lower in all six network × horizon cells. The margin is clearest one month ahead on Visa
  (20 vs. 24 bps) and two to three months ahead on Mastercard (19 vs. 25, 22 vs. 26 bps), and
  small for Visa at three months (33 vs. 35).
* **The multiplier** helps one month ahead (16 vs. 20 bps Mastercard, 20 vs. 34 Visa) and does
  roughly nothing at three months.
* **Intervals are too narrow in places.** Nominal 80 % coverage is 54–57 % for Visa two and
  three months ahead. The biggest miss is early 2026, when annual plans renew for the first
  time: behaviour the training window had never contained, which no interval built from that
  window can anticipate.
* **Identification is a small sample.** Mastercard ECM identified the merchant in 3 months. One
  month ahead the forecast alerted on 2, with 2 false alerts; persistence caught 2, with 1 false.
  That is **not** evidence of better alerting, only of a lower ratio error. The merchant sits
  close to the line, where a few disputes decide the outcome.
* The Visa count never nears 1,500 at this volume, so VAMP cannot identify this merchant however
  high the ratio. The report still shows the ratio, which an acquirer's own portfolio limits may
  care about.

## Limits and next steps

* Fraud reports are assumed (one per fraud-coded dispute, same month). Real TC40s arrive on
  their own schedule and should be forecast from their own feed.
* Pre-dispute resolutions (RDR, alerts) and Compelling Evidence 3.0, which remove items from the
  count, are not modelled. They are the levers a merchant would pull after a warning.
* One delay distribution for all charges. Fraud disputes arrive faster than consumer ones, so a
  shift in mix moves timing; a per-category mixture is the natural refinement.
* One merchant ID, one region, one currency.
