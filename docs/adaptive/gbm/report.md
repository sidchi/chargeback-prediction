# Adaptive conformal calibration under drift

Gradient boosting on synthetic data, trained once on 30,470 charges before 2025-06-30 and then frozen. Static calibration window 2025-10-28 to 2026-01-26; 16 windows of 30 days from 2026-05-26. Label gap 120 days. Target coverage 90.0% of disputes, 90.0% of clean charges. ACI step size 0.05.

**Over 16 walk-forward windows, static calibration's coverage sat an average distance from target of 4.6% on dispute charges (best alternative, rolling: 3.6%, better) and 2.3% on clean charges (best alternative, rolling: 2.4%, no better).**

## Schemes compared

"Windows below" counts windows whose whole Wilson interval sits under the target. Cost prices the review queue (every charge with "dispute" in its set, USD 3 per review, 90% accurate) with paired 95% bootstrap intervals.

| scheme | dispute coverage | worst window | windows below | clean coverage | worst window | windows below | queue share | cost / 1k | saving vs. static / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| static | 87.5% | 75.7% | 2/16 | 88.5% | 84.7% | 9/16 | 64.9% | 4,382 | +0 [+0, +0] |
| rolling | 90.8% | 84.5% | 0/16 | 88.4% | 83.9% | 10/16 | 74.1% | 4,937 | -555 [-567, -542] |
| aci | 88.2% | 75.7% | 2/16 | 88.5% | 84.4% | 9/16 | 67.2% | 4,525 | -142 [-149, -136] |
| rolling+aci | 91.0% | 84.5% | 0/16 | 88.4% | 83.5% | 10/16 | 74.4% | 4,953 | -571 [-583, -557] |

## Dispute coverage by window

| window from | disputes | static | rolling | aci | rolling+aci |
|---|---:|---:|---:|---:|---:|
| 2026-05-26 | 72 | 86.1% | 86.1% | 86.1% | 86.1% |
| 2026-06-25 | 71 | 85.9% | 85.9% | 85.9% | 85.9% |
| 2026-07-25 | 62 | 85.5% | 85.5% | 85.5% | 85.5% |
| 2026-08-24 | 62 | 85.5% | 88.7% | 85.5% | 88.7% |
| 2026-09-23 | 78 | 87.2% | 88.5% | 87.2% | 88.5% |
| 2026-10-23 | 58 | 84.5% | 91.4% | 84.5% | 91.4% |
| 2026-11-22 | 71 | 84.5% | 84.5% | 84.5% | 84.5% |
| 2026-12-22 | 100 | 88.0% | 93.0% | 88.0% | 93.0% |
| 2027-01-21 | 97 | 91.8% | 94.8% | 91.8% | 94.8% |
| 2027-02-20 | 70 | **81.4%** | 88.6% | **81.4%** | 88.6% |
| 2027-03-22 | 74 | **75.7%** | 87.8% | **75.7%** | 89.2% |
| 2027-04-21 | 84 | 86.9% | 91.7% | 90.5% | 92.9% |
| 2027-05-21 | 79 | 97.5% | 98.7% | 97.5% | 98.7% |
| 2027-06-20 | 89 | 88.8% | 91.0% | 91.0% | 91.0% |
| 2027-07-20 | 102 | 93.1% | 95.1% | 95.1% | 95.1% |
| 2027-08-19 | 47 | 93.6% | 97.9% | 97.9% | 97.9% |

Bold: the window's interval lies wholly below target.

## Clean coverage by window

| window from | cleans | static | rolling | aci | rolling+aci |
|---|---:|---:|---:|---:|---:|
| 2026-05-26 | 6,289 | 91.4% | 91.4% | 91.4% | 91.4% |
| 2026-06-25 | 6,354 | 90.9% | 92.0% | 90.9% | 92.0% |
| 2026-07-25 | 6,394 | 91.4% | 92.3% | 91.4% | 92.3% |
| 2026-08-24 | 6,502 | 90.6% | 90.8% | 90.6% | 90.8% |
| 2026-09-23 | 6,461 | 91.2% | 90.1% | 91.2% | 90.1% |
| 2026-10-23 | 6,535 | 90.8% | **89.2%** | 90.7% | **89.2%** |
| 2026-11-22 | 6,601 | 90.8% | 89.5% | 90.7% | 89.4% |
| 2026-12-22 | 7,032 | **85.5%** | **84.8%** | **85.3%** | **84.3%** |
| 2027-01-21 | 7,164 | **84.7%** | **83.9%** | **84.4%** | **83.5%** |
| 2027-02-20 | 6,953 | **86.7%** | **85.9%** | **86.4%** | **85.7%** |
| 2027-03-22 | 6,888 | **88.1%** | **87.4%** | **87.8%** | **86.9%** |
| 2027-04-21 | 6,926 | **88.3%** | **87.5%** | **88.0%** | **87.2%** |
| 2027-05-21 | 7,014 | **87.4%** | **87.9%** | **87.3%** | **87.9%** |
| 2027-06-20 | 7,066 | **86.9%** | **88.1%** | **86.9%** | **88.3%** |
| 2027-07-20 | 7,135 | **86.5%** | **88.0%** | **86.7%** | **88.4%** |
| 2027-08-19 | 3,618 | **85.9%** | **87.2%** | **86.1%** | **87.6%** |

Bold: the window's interval lies wholly below target.

## ACI step size

Plain ACI at other step sizes. A step of 0 is static calibration.

| scheme | dispute coverage | worst window | windows below | clean coverage | worst window | windows below | queue share | cost / 1k | saving vs. static / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| aci, γ = 0.01 | 87.5% | 75.7% | 2/16 | 88.5% | 84.5% | 9/16 | 64.9% | 4,382 | +0 [+0, +0] |
| aci, γ = 0.05 | 88.2% | 75.7% | 2/16 | 88.5% | 84.4% | 9/16 | 67.2% | 4,525 | -142 [-149, -136] |
| aci, γ = 0.2 | 90.5% | 84.5% | 0/16 | 88.3% | 83.9% | 9/16 | 72.8% | 4,850 | -468 [-479, -456] |

## Caveats

- Rolling calibration gives up the split-conformal guarantee under drift just as static calibration does; ACI's bound is on the long-run average miss rate, not on any one window.
- Labels mature after 120 days, so no scheme can react to a shift sooner than that.
- The first 5 windows could not receive any feedback; ACI had 11 updates, too few for its long-run bound to say much.
- The step size and calibration width were fixed before looking at results. Choosing them from the tables below would be tuning on the test windows.
