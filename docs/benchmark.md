# Benchmark on a public dataset

Everything else in this repository runs on synthetic data, which can only confirm the
patterns it was built with. `cbp benchmark` runs the same baseline models, metrics and cost
model on a public dataset of real (truncated) card transactions as an outside check.

```bash
# 1. Download the archive from Kaggle (needs a free account) and unzip it:
#    https://www.kaggle.com/datasets/dmirandaalves/predict-chargeback-frauds-payment
unzip archive.zip -d data/kaggle            # → data/kaggle/df.csv  (data/ is git-ignored)

# 2. Run the benchmark (about two seconds, plus the bootstrap):
uv run cbp benchmark --data data/kaggle/df.csv                     # writes artifacts/benchmark/
uv run cbp benchmark --data data/kaggle/df.csv --label-gap-days 7  # leave a week of labels out
```

The committed results are in [benchmark/report.md](benchmark/report.md) (machine-readable:
[benchmark/benchmark.json](benchmark/benchmark.json)).

## The dataset, and why it isn't in the repository

[Predict Chargeback Frauds](https://www.kaggle.com/datasets/dmirandaalves/predict-chargeback-frauds-payment)
is one CSV of 11,127 card transactions from a single merchant in May 2015, with four
columns: the card number truncated to BIN + last four (`412345******0001`), a timestamp, the
amount and a `Yes`/`No` chargeback flag (5.1% yes). The currency, time zone, merchant
category and chargeback reason codes are not documented.

The repository does not redistribute it:

- **The license isn't stated with the files**, so the only safe assumption is that the data
  stays where its publisher put it.
- **It is derived from real cardholders.** BIN + last four is the PCI DSS display format, not
  a full card number, but it is still real payment data. The loader replaces the truncated
  number with a salted hash as it parses (`benchmark/kaggle.py`). Generated reports contain
  aggregates only: no rows, card numbers, card keys or BINs, and a test checks this.
- **Tests never need it.** `tests/test_benchmark.py` writes files in the same format from
  invented cards, so CI exercises the loader, features and runner without Kaggle.

## Features

Four columns can't support the synthetic pipeline's 30 features: there are no reason codes,
subscriptions, account-updater events, retries, IP addresses or customer accounts. What they
do support is how a card behaved *before* each charge. `benchmark/features.py` computes 15
features from earlier transactions only, on the same card or the same issuer BIN: amount, time
of day, network, card velocity over 1 hour, 24 hours, 7 days and all history, amount spent and
distinct amounts in 24 hours, hours since the card's previous charge, a repeated-amount flag,
and BIN volume. The report's feature table describes each one.

Two leakage traps are avoided on purpose:

- **No "this card had a chargeback before" feature.** Chargebacks arrive weeks after the
  charge, so within a 30-day file almost none would be known when the next charge is scored.
  The labels in the file are final, and using them would quietly read the future.
- **Issuer risk is learned from training rows only, out of fold.** `bin_chargeback_rate` is
  each BIN's chargeback rate, shrunk towards the overall rate (`fit_bin_risk`). Test rows use
  the rate fitted on the whole training window. Training rows get the rate from the *other*
  folds, so a BIN seen once with a chargeback doesn't hand the model its own label. A test
  checks exactly that case.

Transactions that share a timestamp are not treated as earlier than each other, and a test
checks that appending later transactions never changes an earlier row's features.

## Protocol

Fixed before looking at test results, and the same as the synthetic pipeline wherever the data
allows:

- **Time split**: the last 7 days are the test window (2,752 charges, 174 chargebacks).
- **Three models**: logistic regression on the amount alone (no history, the naive baseline),
  then the repository's logistic regression and gradient-boosting baselines with their
  hyper-parameters unchanged.
- **Metrics**: PR-AUC with a stratified bootstrap interval, precision and recall at review
  budgets, Brier score and ECE, a paired bootstrap for the gain over the amount-only model,
  and permutation importance on the test window.
- **Dollars**: the default `CostModel` and the per-amount expected-cost rule from
  `cbp evaluate`. The unit economics are illustrative and the currency is unknown, so read the
  savings as a share of the approve-everything cost, not as money.

## What it shows

- **History is almost all of the signal.** The amount alone is barely better than random
  (PR-AUC 0.10 against a 6.3% base rate). With card history, both models reach about 0.67, a
  10× lift. The paired gain is +0.58 with a 95% interval of [+0.51, +0.64]. The top 1% of
  scores are 96-100% chargebacks.
- **Chargebacks come in bursts.** 88% of all chargebacks fall on cards that received more
  than one: a stolen card used repeatedly in a short time, not one-off friendly fraud. Hours
  since the card's previous charge is the most important feature by a wide margin, followed by
  the issuer's chargeback rate.
- **The first charge of a burst is invisible.** 24% of test chargebacks are on a card's first
  transaction in the data, with no history to go on. That is the main reason recall at a 5%
  review budget stops at about 56%. Catching those needs signals this dataset lacks: device,
  IP, email and account age, which are what the synthetic pipeline models.
- **Calibration holds without re-weighting.** ECE is about 0.01-0.014 for both history
  models. This matches the repository's choice not to class-weight, and it is what lets the
  expected-cost rule work. Gradient boosting saves about 46% of the approve-everything cost
  while declining 11 good charges; logistic regression saves 27%.
- **Linear vs. trees is a wash on ranking.** The PR-AUC intervals overlap almost completely.
  Gradient boosting's advantage shows up in dollars: fewer false declines among the charges
  it blocks.
- **Robust to a label gap.** With `--label-gap-days 7` (the last training week dropped, as if
  its chargebacks hadn't arrived yet), PR-AUC stays within 0.01 for both models. The
  strongest features need no labels at all.

## How it compares with the synthetic data

The synthetic generator models a subscription merchant where much of the risk is friendly
fraud on renewals (Visa 13.2, 10.4), with card-testing fraudsters as one persona among four.
This dataset looks like that one persona: bursts of fraud on stolen cards. So the benchmark
confirms the velocity and burst features and the modelling choices (calibrated models,
cost-based decisions, bootstrap intervals). It says nothing about friendly-fraud detection,
reason-code reasoning or representment, which need fields this dataset doesn't have.

## Limits

- One merchant, one month, 2015. A single 7-day test window holds 174 chargebacks, hence the
  intervals.
- Labels are final, and the default protocol trains up to the test window with no label gap.
  That is optimistic for anything that learns from labels; the gap option above checks it.
- Permutation importance understates features that share information (the velocity counts
  overlap), so read the ranking, not the exact numbers.
- The license is unknown. Check the dataset page before using it for anything beyond
  personal evaluation.
