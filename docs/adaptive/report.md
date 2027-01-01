# Adaptive conformal calibration under drift

Logistic regression on synthetic data, trained once on 30,470 charges before 2025-06-30 and then frozen. Static calibration window 2025-10-28 to 2026-01-26; 16 windows of 30 days from 2026-05-26. Label gap 120 days. Target coverage 90.0% of disputes, 90.0% of clean charges. ACI step size 0.05.

**Over 16 walk-forward windows, static calibration's coverage sat an average distance from target of 6.5% on dispute charges (best alternative, aci: 6.2%, better) and 9.1% on clean charges (best alternative, rolling+aci: 2.3%, better).**

## Schemes compared

"Windows below" counts windows whose whole Wilson interval sits under the target. Cost prices the review queue (every charge with "dispute" in its set, USD 3 per review, 90% accurate) with paired 95% bootstrap intervals.

| scheme | dispute coverage | worst window | windows below | clean coverage | worst window | windows below | queue share | cost / 1k | saving vs. static / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| static | 96.5% | 90.0% | 0/16 | 80.9% | 75.1% | 16/16 | 98.8% | 6,384 | +0 [+0, +0] |
| rolling | 89.2% | 65.0% | 2/16 | 86.9% | 85.6% | 16/16 | 93.5% | 6,065 | +318 [+291, +344] |
| aci | 95.6% | 87.0% | 0/16 | 83.6% | 82.9% | 16/16 | 98.7% | 6,381 | +3 [-6, +11] |
| rolling+aci | 88.4% | 64.0% | 2/16 | 87.7% | 85.6% | 15/16 | 91.8% | 5,967 | +416 [+388, +442] |

## Dispute coverage by window

| window from | disputes | static | rolling | aci | rolling+aci |
|---|---:|---:|---:|---:|---:|
| 2026-05-26 | 72 | 100.0% | 100.0% | 100.0% | 100.0% |
| 2026-06-25 | 71 | 98.6% | 98.6% | 98.6% | 98.6% |
| 2026-07-25 | 62 | 98.4% | 98.4% | 98.4% | 98.4% |
| 2026-08-24 | 62 | 98.4% | 96.8% | 98.4% | 96.8% |
| 2026-09-23 | 78 | 96.2% | 88.5% | 96.2% | 88.5% |
| 2026-10-23 | 58 | 96.6% | 91.4% | 96.6% | 91.4% |
| 2026-11-22 | 71 | 100.0% | 91.5% | 98.6% | 90.1% |
| 2026-12-22 | 100 | 90.0% | **65.0%** | 87.0% | **64.0%** |
| 2027-01-21 | 97 | 92.8% | **69.1%** | 89.7% | **66.0%** |
| 2027-02-20 | 70 | 100.0% | 88.6% | 100.0% | 84.3% |
| 2027-03-22 | 74 | 95.9% | 90.5% | 95.9% | 86.5% |
| 2027-04-21 | 84 | 96.4% | 88.1% | 96.4% | 88.1% |
| 2027-05-21 | 79 | 96.2% | 94.9% | 96.2% | 94.9% |
| 2027-06-20 | 89 | 97.8% | 95.5% | 95.5% | 95.5% |
| 2027-07-20 | 102 | 96.1% | 96.1% | 96.1% | 96.1% |
| 2027-08-19 | 47 | 93.6% | 89.4% | 91.5% | 91.5% |

Bold: the window's interval lies wholly below target.

## Clean coverage by window

| window from | cleans | static | rolling | aci | rolling+aci |
|---|---:|---:|---:|---:|---:|
| 2026-05-26 | 6,289 | **85.6%** | **85.6%** | **85.6%** | **85.6%** |
| 2026-06-25 | 6,354 | **84.7%** | **86.0%** | **84.7%** | **86.0%** |
| 2026-07-25 | 6,394 | **84.4%** | **86.5%** | **84.4%** | **86.5%** |
| 2026-08-24 | 6,502 | **83.0%** | **86.0%** | **83.0%** | **86.0%** |
| 2026-09-23 | 6,461 | **83.3%** | **87.1%** | **83.3%** | **87.1%** |
| 2026-10-23 | 6,535 | **82.7%** | **87.1%** | **83.2%** | **87.3%** |
| 2026-11-22 | 6,601 | **82.4%** | **87.5%** | **83.4%** | **87.9%** |
| 2026-12-22 | 7,032 | **81.9%** | **87.6%** | **83.2%** | **88.3%** |
| 2027-01-21 | 7,164 | **82.1%** | **88.6%** | **84.1%** | 89.5% |
| 2027-02-20 | 6,953 | **80.3%** | **87.7%** | **83.0%** | **88.7%** |
| 2027-03-22 | 6,888 | **79.2%** | **87.6%** | **82.9%** | **88.9%** |
| 2027-04-21 | 6,926 | **78.4%** | **86.9%** | **83.0%** | **88.3%** |
| 2027-05-21 | 7,014 | **77.5%** | **86.9%** | **83.2%** | **88.3%** |
| 2027-06-20 | 7,066 | **76.5%** | **86.2%** | **83.3%** | **87.8%** |
| 2027-07-20 | 7,135 | **76.0%** | **86.4%** | **84.1%** | **88.2%** |
| 2027-08-19 | 3,618 | **75.1%** | **86.1%** | **84.7%** | **88.0%** |

Bold: the window's interval lies wholly below target.

## ACI step size

Plain ACI at other step sizes. A step of 0 is static calibration.

| scheme | dispute coverage | worst window | windows below | clean coverage | worst window | windows below | queue share | cost / 1k | saving vs. static / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| aci, γ = 0.01 | 96.2% | 90.0% | 0/16 | 81.5% | 77.3% | 16/16 | 98.8% | 6,381 | +2 [-2, +6] |
| aci, γ = 0.05 | 95.6% | 87.0% | 0/16 | 83.6% | 82.9% | 16/16 | 98.7% | 6,381 | +3 [-6, +11] |
| aci, γ = 0.2 | 93.8% | 81.4% | 2/16 | 89.7% | 83.0% | 8/16 | 98.3% | 6,338 | +46 [+29, +62] |

## Caveats

- Rolling calibration gives up the split-conformal guarantee under drift just as static calibration does; ACI's bound is on the long-run average miss rate, not on any one window.
- Labels mature after 120 days, so no scheme can react to a shift sooner than that.
- The first 5 windows could not receive any feedback; ACI had 11 updates, too few for its long-run bound to say much.
- The step size and calibration width were fixed before looking at results. Choosing them from the tables below would be tuning on the test windows.
