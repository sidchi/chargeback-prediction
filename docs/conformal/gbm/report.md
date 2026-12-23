# Conformal prediction sets

Gradient boosting on synthetic data. Class-conditional (Mondrian) split-conformal sets calibrated on a held-out window, tested on the newest one. Target miss rates: disputes α = 0.1, clean charges α = 0.1.

**On the test window the sets cover 93.0% of disputes (target 90.0%) and 86.3% of clean charges (target 90.0%); when calibration and test rows are shuffled together the same procedure covers 88.1% and 90.1%. The shortfall in clean coverage on the real split, absent in the shuffled control, points to distribution shift between the calibration and test windows rather than a calibration bug. Reviewing every charge whose set contains "dispute" queues 77.4% of traffic to catch 93.0% of disputes.**

## Windows

| window | from | rows | disputes | dispute rate |
|---|---|---:|---:|---:|
| train | start | 85,960 | 1,139 | 1.3% |
| calibration | 2026-08-04 | 13,189 | 129 | 1.0% |
| test | 2027-02-01 | 50,575 | 598 | 1.2% |

Label gaps of 120 days precede the calibration and test windows; 52,576 rows inside them and 29,662 immature rows were left out.

Calibrated thresholds: "dispute" is in the set when the score is at least 0.0046; "clean" is in the set when the score is at most 0.0089.

## Does the guarantee hold?

| class | test rows | covered | target | observed 95% interval | verdict | shuffled control |
|---|---:|---:|---:|---|---|---|
| dispute | 598 | 556 | 90.0% | 93.0% [90.6%, 94.8%] | meets target | 88.1% [84.3%, 91.1%] |
| clean | 49,977 | 43,154 | 90.0% | 86.3% [86.0%, 86.6%] | **below target** | 90.1% [89.7%, 90.4%] |

The control pools the calibration and test rows, shuffles them, calibrates on one half and measures on the other. There the rows are exchangeable by construction, so the guarantee must hold. A gap between the two columns is the data changing over time, not a defect in the method.

## What the sets say

Mean set size 1.63.

| set | decision | charges | share | disputes | dispute rate |
|---|---|---:|---:|---:|---:|
| `{clean}` | approve | 11,442 | 22.6% | 42 | 0.4% |
| `{dispute}` | block | 7,247 | 14.3% | 424 | 5.9% |
| `{clean, dispute}` | review (both) | 31,886 | 63.0% | 132 | 0.4% |
| `{}` | review (empty) | 0 | 0.0% | 0 | n/a |

## What a recall guarantee costs

"Dispute is in the set" is a score cutoff with a proven recall. The table sweeps the miss rate α and shows the review queue each level needs. *Naive* is the cutoff a team would pick from training-set scores alone, with no calibration window and no guarantee. The last two columns price the queue on the cost model: every charge in it goes to the desk, the rest ship.

| α | cutoff | dispute coverage | naive coverage | queue share | queue precision | cost / 1k | vs. expected-cost rule / 1k |
|---:|---:|---|---|---:|---:|---:|---|
| 0.05 | 0.0042 | 95.0% [92.9%, 96.5%] | 86.6% [83.7%, 89.1%] | 82.9% | 1.4% | 5,478 | -4,657 [-4,719, -4,598] |
| 0.1 | 0.0046 | 93.0% [90.6%, 94.8%] | 81.6% [78.3%, 84.5%] | 77.4% | 1.4% | 5,161 | -4,340 [-4,401, -4,279] |
| 0.2 | 0.0048 | 85.8% [82.8%, 88.4%] | 78.3% [74.8%, 81.4%] | 49.1% | 2.1% | 3,506 | -2,685 [-2,752, -2,622] |
| 0.3 | 0.0057 | 78.6% [75.1%, 81.7%] | 72.6% [68.9%, 76.0%] | 28.1% | 3.3% | 2,303 | -1,482 [-1,546, -1,422] |
| 0.5 | 0.0463 | 52.0% [48.0%, 56.0%] | 46.5% [42.5%, 50.5%] | 3.9% | 15.7% | 771 | +50 [+0, +100] |

## Over time

Coverage by month of the test window, at the configured α. Exchangeability is an assumption about the future; this is where it is checked.

| month | charges | disputes | dispute coverage | clean coverage |
|---|---:|---:|---|---|
| 2027-02 | 6,609 | 78 | 96.2% [89.3%, 98.7%] | 83.8% [82.9%, 84.7%] |
| 2027-03 | 7,187 | 69 | 89.9% [80.5%, 95.0%] | 87.6% [86.8%, 88.4%] |
| 2027-04 | 6,912 | 81 | 88.9% [80.2%, 94.0%] | 87.8% [87.0%, 88.6%] |
| 2027-05 | 7,293 | 79 | 93.7% [86.0%, 97.3%] | 87.1% [86.3%, 87.9%] |
| 2027-06 | 7,153 | 86 | 91.9% [84.1%, 96.0%] | 86.3% [85.5%, 87.1%] |
| 2027-07 | 7,463 | 100 | 94.0% [87.5%, 97.2%] | 86.3% [85.5%, 87.1%] |
| 2027-08 | 7,473 | 97 | 95.9% [89.9%, 98.4%] | 85.6% [84.8%, 86.4%] |
| 2027-09 | 485 | 8 | 87.5% [52.9%, 97.8%] | 80.9% [77.2%, 84.2%] |

Months with at least 20 disputes whose interval sits wholly below target: none.

## Cost comparison (USD per 1,000 charges)

Review desk: USD 3 per review, 90% accurate (illustrative). 95% bootstrap intervals, stratified by label.

| policy | cost / 1k | saving vs. approve-all |
|---|---|---|
| Approve everything (no model) | 1,002 [963, 1,041] | +0 [+0, +0] |
| Expected-cost rule (per amount) | 821 [764, 877] | +181 [+123, +239] |
| Review queue: dispute in set (α = 0.1) | 5,161 [5,129, 5,189] | -4,158 [-4,204, -4,108] |

Saving of the review queue over the expected-cost rule (positive means cheaper), by review cost and desk accuracy:

| review cost | 80% accurate | 90% accurate | 100% accurate |
|---:|---:|---:|---:|
| USD 1 | -5,584 | -2,792 | -0 |
| USD 3 | -7,131 | -4,340 | -1,548 |
| USD 10 | -12,548 | -9,756 | -6,964 |

## Caveats

- The guarantee is marginal over calibration draws and per class, not per charge: it says 90% of disputes land in a set containing "dispute", not that any one set is right with 90% probability. It needs calibration and test rows to be exchangeable; `cbp monitor` and the monthly table below are how to notice when they stop being.
- Coverage on the newest window is below target. Calibrate on the most recent mature window, shorten the label gap only if you accept its optimism, or use an adaptive scheme that updates thresholds as labels arrive.
- Review desk figures (USD 3 per review, 90% accurate) and the cost model are illustrative. The sets ignore the charge amount; the expected-cost rule does not, which is most of why it is cheaper.
