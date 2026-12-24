# Conformal prediction sets

Logistic regression on synthetic data. Class-conditional (Mondrian) split-conformal sets calibrated on a held-out window, tested on the newest one. Target miss rates: disputes α = 0.1, clean charges α = 0.1.

**On the test window the sets cover 92.3% of disputes (target 90.0%) and 86.2% of clean charges (target 90.0%); when calibration and test rows are shuffled together the same procedure covers 90.9% and 90.0%. The shortfall in clean coverage on the real split, absent in the shuffled control, points to distribution shift between the calibration and test windows rather than a calibration bug. Reviewing every charge whose set contains "dispute" queues 73.1% of traffic to catch 92.3% of disputes.**

## Windows

| window | from | rows | disputes | dispute rate |
|---|---|---:|---:|---:|
| train | start | 85,960 | 1,139 | 1.3% |
| calibration | 2026-08-04 | 13,189 | 129 | 1.0% |
| test | 2027-02-01 | 50,575 | 598 | 1.2% |

Label gaps of 120 days precede the calibration and test windows; 52,576 rows inside them and 29,662 immature rows were left out.

Calibrated thresholds: "dispute" is in the set when the score is at least 0.0049; "clean" is in the set when the score is at most 0.0111.

## Does the guarantee hold?

| class | test rows | covered | target | observed 95% interval | verdict | shuffled control |
|---|---:|---:|---:|---|---|---|
| dispute | 598 | 552 | 90.0% | 92.3% [89.9%, 94.2%] | meets target | 90.9% [87.4%, 93.5%] |
| clean | 49,977 | 43,056 | 90.0% | 86.2% [85.8%, 86.5%] | **below target** | 90.0% [89.7%, 90.4%] |

The control pools the calibration and test rows, shuffles them, calibrates on one half and measures on the other. There the rows are exchangeable by construction, so the guarantee must hold. A gap between the two columns is the data changing over time, not a defect in the method.

## What the sets say

Mean set size 1.59.

| set | decision | charges | share | disputes | dispute rate |
|---|---|---:|---:|---:|---:|
| `{clean}` | approve | 13,600 | 26.9% | 46 | 0.3% |
| `{dispute}` | block | 7,351 | 14.5% | 430 | 5.8% |
| `{clean, dispute}` | review (both) | 29,624 | 58.6% | 122 | 0.4% |
| `{}` | review (empty) | 0 | 0.0% | 0 | n/a |

## What a recall guarantee costs

"Dispute is in the set" is a score cutoff with a proven recall. The table sweeps the miss rate α and shows the review queue each level needs. *Naive* is the cutoff a team would pick from training-set scores alone, with no calibration window and no guarantee. The last two columns price the queue on the cost model: every charge in it goes to the desk, the rest ship.

| α | cutoff | dispute coverage | naive coverage | queue share | queue precision | cost / 1k | vs. expected-cost rule / 1k |
|---:|---:|---|---|---:|---:|---:|---|
| 0.05 | 0.0036 | 97.0% [95.3%, 98.1%] | 97.0% [95.3%, 98.1%] | 92.1% | 1.2% | 6,030 | -5,156 [-5,222, -5,099] |
| 0.1 | 0.0049 | 92.3% [89.9%, 94.2%] | 92.8% [90.5%, 94.6%] | 73.1% | 1.5% | 4,924 | -4,050 [-4,118, -3,984] |
| 0.2 | 0.0066 | 83.6% [80.4%, 86.4%] | 84.6% [81.5%, 87.3%] | 45.3% | 2.2% | 3,274 | -2,400 [-2,471, -2,338] |
| 0.3 | 0.0073 | 80.4% [77.1%, 83.4%] | 74.6% [70.9%, 77.9%] | 34.9% | 2.7% | 2,665 | -1,791 [-1,862, -1,724] |
| 0.5 | 0.0566 | 54.2% [50.2%, 58.1%] | 55.0% [51.0%, 59.0%] | 4.3% | 15.1% | 847 | +27 [-35, +80] |

## Over time

Coverage by month of the test window, at the configured α. Exchangeability is an assumption about the future; this is where it is checked.

| month | charges | disputes | dispute coverage | clean coverage |
|---|---:|---:|---|---|
| 2027-02 | 6,609 | 78 | 96.2% [89.3%, 98.7%] | 83.9% [83.0%, 84.8%] |
| 2027-03 | 7,187 | 69 | 85.5% [75.3%, 91.9%] | 87.2% [86.4%, 87.9%] |
| 2027-04 | 6,912 | 81 | 85.2% [75.9%, 91.3%] | 87.8% [87.0%, 88.5%] |
| 2027-05 | 7,293 | 79 | 96.2% [89.4%, 98.7%] | 87.1% [86.3%, 87.9%] |
| 2027-06 | 7,153 | 86 | 93.0% [85.6%, 96.8%] | 85.9% [85.1%, 86.7%] |
| 2027-07 | 7,463 | 100 | 93.0% [86.3%, 96.6%] | 86.0% [85.2%, 86.8%] |
| 2027-08 | 7,473 | 97 | 94.8% [88.5%, 97.8%] | 85.5% [84.7%, 86.3%] |
| 2027-09 | 485 | 8 | 100.0% [67.6%, 100.0%] | 80.1% [76.3%, 83.4%] |

Months with at least 20 disputes whose interval sits wholly below target: none.

## Cost comparison (USD per 1,000 charges)

Review desk: USD 3 per review, 90% accurate (illustrative). 95% bootstrap intervals, stratified by label.

| policy | cost / 1k | saving vs. approve-all |
|---|---|---|
| Approve everything (no model) | 1,002 [963, 1,041] | +0 [+0, +0] |
| Expected-cost rule (per amount) | 875 [814, 928] | +128 [+69, +190] |
| Review queue: dispute in set (α = 0.1) | 4,924 [4,892, 4,953] | -3,922 [-3,969, -3,871] |

Saving of the review queue over the expected-cost rule (positive means cheaper), by review cost and desk accuracy:

| review cost | 80% accurate | 90% accurate | 100% accurate |
|---:|---:|---:|---:|
| USD 1 | -5,268 | -2,588 | +92 |
| USD 3 | -6,730 | -4,050 | -1,370 |
| USD 10 | -11,847 | -9,167 | -6,488 |

## Caveats

- The guarantee is marginal over calibration draws and per class, not per charge: it says 90% of disputes land in a set containing "dispute", not that any one set is right with 90% probability. It needs calibration and test rows to be exchangeable; `cbp monitor` and the monthly table below are how to notice when they stop being.
- Coverage on the newest window is below target. Calibrate on the most recent mature window, shorten the label gap only if you accept its optimism, or use an adaptive scheme that updates thresholds as labels arrive.
- Review desk figures (USD 3 per review, 90% accurate) and the cost model are illustrative. The sets ignore the charge amount; the expected-cost rule does not, which is most of why it is cheaper.
