# Segment robustness

An aggregate metric is a traffic-weighted average. A dispute model can have a good PR-AUC and a
dispute count close to its forecast while being badly wrong for one plan or one card network.
`cbp evaluate --data` and `cbp monitor --data` look for that.

```bash
uv run cbp generate
uv run cbp features
uv run cbp train
uv run cbp evaluate --data data/synthetic                  # segments.md + a model-card section
uv run cbp monitor --data data/synthetic --fail-on alert   # segment checks count towards --fail-on
```

Generated output for the default dataset: [evaluation/segments.md](evaluation/segments.md)
(machine-readable: [evaluation/segments.json](evaluation/segments.json)) and the "Worst segments"
section of the [model card](evaluation/model_card.md).

> All data is synthetic.

## Segments

| Dimension | Values | Source |
|---|---|---|
| Network | `visa`, `mastercard` | the charge |
| BIN country | issuer country | the charge |
| Plan | `monthly`, `annual`, `one_off` | the charge's subscription, if any |
| Account tenure | `< 30`, `30-179`, `180-364`, `365+` days | account creation to the charge |

They are joined from the raw tables by transaction id and are never model inputs. A charge that
cannot be joined is an error: a robustness report that silently drops unmatched rows describes
only the traffic that happened to join.

## Method

- **Ranking** is reported as PR-AUC and as *lift*, PR-AUC divided by the segment's own base rate.
  A random scorer's PR-AUC equals the base rate, so raw PR-AUC is not comparable between a
  segment with 12% disputes and one with 1%. Both are withheld below 15 disputes.
- **Calibration** compares a segment's dispute count with the sum of its predicted
  probabilities, using the exact Poisson-binomial distribution. The normal approximation used by
  the windowed monitor is fine for thousands of charges and poor in the tail when a segment
  expects a handful of disputes.
- **Multiple testing.** The default data has 17 segments. At an uncorrected 5% level, a perfectly
  calibrated model would be accused of something in a large share of runs, so p-values are
  Holm-adjusted. Holm controls the family-wise error rate under arbitrary dependence, which is
  needed because every charge appears once in each dimension.
- **Cost** is the saving per 1,000 charges of the same expected-cost blocking rule as the main
  evaluation, with a stratified bootstrap interval inside the segment.

## What it finds on the default dataset

The logistic regression's aggregate calibration holds in every monitoring window that has
matured labels (see [monitoring.md](monitoring.md)). Split by plan, on the test window, it does
not:

| Plan | Charges | Disputes | Expected | Observed / expected | Holm p |
|---|---:|---:|---:|---:|---:|
| Annual | 466 | 58 | 26.1 | 2.23 | < 0.001 |
| Monthly | 5,756 | 47 | 86.4 | 0.54 | < 0.001 |

It expects less than half the annual disputes and nearly twice the monthly ones, and the two
errors partly cancel in the total. The training window is January to July 2025 and the merchant
launched in January, so no annual subscription had renewed when the model was fitted: the
pattern that drives annual disputes (forgetting a yearly renewal) was not in the training data.

This matters because the expected-cost rule consumes the probability itself. An
under-predicted segment is under-blocked and an over-predicted one is over-blocked, whatever the
aggregate says. The finding points at specific fixes: a plan feature, a recalibration layer by
plan, or holding annual renewals on a softer action until a full cycle of labels exists.

## Reading the results

- **"Worst" is selected.** The weakest lift and the lowest saving are minima over many noisy
  estimates and are biased towards bad luck. They are prompts to look closer. Only the
  calibration verdicts are corrected for multiple testing.
- **Not rejecting is not passing.** A BIN country with six disputes cannot reject much.
- **The monitor pools time.** Segment checks use all matured charges since the training date,
  because a 30-day window leaves most segments nearly empty. A segment that broke last month
  takes longer to show than one that was always wrong.
- **One-way slices only.** Intersections (annual × Mastercard) run out of disputes quickly on
  this volume. With production traffic, a hierarchical model that shrinks small cells towards
  their parents would be the next step.
