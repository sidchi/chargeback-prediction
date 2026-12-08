# Pre-billing intervention policy

`cbp evaluate` turns the dispute score into one binary decision: charge the renewal or block
it. A subscription merchant has more options than that before a renewal is billed, and most
of them are cheaper than blocking. `cbp intervene` chooses one of four actions per renewal
from the score, the amount and per-action costs and effects, then evaluates the choice
offline on synthetic counterfactual outcomes.

```bash
# Annual plans first renew after a year, so use the long history (same as docs/backtest.md):
uv run cbp generate --out data/long --start 2023-01-01 --days 1095 --customers 20000
uv run cbp features --data data/long --out data/features-long.csv
uv run cbp intervene --data data/long --features data/features-long.csv   # writes artifacts/intervention/
uv run cbp intervene --data data/long --features data/features-long.csv --model gbm
```

The generated report for that history is [intervention/report.md](intervention/report.md)
(machine-readable: [intervention/intervention.json](intervention/intervention.json)).

> All data is synthetic, and every action effect below is an illustrative assumption, not a
> measurement. What this item builds is the decision rule and an honest way to evaluate it.

## The four actions

| Action | What happens | What it costs when it goes wrong |
|---|---|---|
| **charge** | Bill as scheduled, with the usual soft-decline retry schedule. | A chargeback if the customer disputes. |
| **remind** | Email first ("your plan renews on 12 March for $149; manage or cancel here"), then bill. A customer who forgot about the subscription can cancel instead of disputing. | Some happy customers cancel too, and a cancellation loses their whole lifetime value. |
| **step-up** | Bring the customer on-session to authenticate the renewal with 3-D Secure. A fraudster usually can't. An authenticated charge shifts liability for *fraud-coded* disputes to the issuer. | Off-session customers often don't come back to complete the challenge; the renewal is lost like a false decline. Liability shift doesn't cover "cancelled recurring" (13.2 / 4853). |
| **skip** | Don't bill this cycle. | A good customer's renewal is lost: the false-decline cost from `cbp evaluate`. |

## The decision rule

For a renewal with calibrated dispute probability `p` and amount `a`, the expected cost of
action `x` is

```
E[x] = fee_x
     + p · Σ_s w_s · (1 − avoid_x[s]) · C_dispute(x, s, a)     would-be disputers
     + (1 − p) · legit_loss_x · C_loss(x, a)                    customers who would pay
```

and the policy takes the cheapest action (ties go to `charge`). `C_dispute` is the full
chargeback cost from `CostModel` (unrecovered amount, network fee, handling), or only the
handling cost when the action shifts liability and the dispute is fraud-coded. `C_loss` is the
false-decline cost for a lost renewal, or margin plus the full lifetime value for a reminder
that makes a good customer cancel.

With only `charge` and `skip` allowed this is exactly the expected-cost block rule from
`cbp evaluate`; `tests/test_intervention.py` checks that on random inputs. So the four-action
policy is a strict generalisation, and the comparison that matters is the two of them on the
same score.

### Why the planner needs more than the score

The score says *whether* a renewal will be disputed. Which action helps depends on *why*: a
reminder works on a forgotten subscription and does nothing to a stolen card; a step-up is the
reverse. So the planner also needs `w_s`, the share of disputes in each segment. The reason a
customer disputes isn't observable, but the dispute's **category** (fraud vs. consumer) is, on
past disputes. `CategoryMix` estimates P(category | disputed, score bin) on the training
window's disputed renewals, in equal-count score bins shrunk toward the pooled mix, and the
planner's beliefs about each action are keyed by category.

## Evaluating it offline: synthetic counterfactuals

History only records what happened when every renewal was charged. It never says what a
reminder would have done. On real data this is the central problem of offline policy
evaluation (see [below](#measuring-the-effects-for-real)). The synthetic data can sidestep it
because the generator knows each customer's hidden **driver**:

| Driver | From the generator | Planner sees |
|---|---|---|
| Forgotten subscription | `forgetful` persona, friendly-fraud dispute | category only |
| Billed after cancelling | `forgetful` persona who did cancel; a legitimate 13.2 | category only |
| Serial disputer | `serial_disputer` persona | category only |
| Stolen card | `fraudster` persona; the real cardholder disputes | category only |
| Genuine complaint | `good` persona | category only |

Two response models therefore exist side by side, both `ResponseModel`s:

- the **world** (`default_world`), keyed by driver, which the simulator uses to decide what
  each renewal would have done under each action;
- the planner's **beliefs** (`default_beliefs`), keyed by category, which are coarser on
  purpose, as a merchant's priors would be.

Both tables are printed in the report. Every test-window renewal gets one uniform draw `u`. A
would-be disputer's dispute is avoided under action `x` iff `u < avoid_x[driver]`; a customer
who would have paid is lost iff `u < legit_loss_x`. The same `u` is used for every action and
every policy (common random numbers), so two policies that agree on a row get the same outcome
there, and bootstrap intervals on their difference are paired. A test checks that `charge` and
`skip` reproduce `cbp evaluate`'s per-row costs exactly.

## What it finds on the default data

From [intervention/report.md](intervention/report.md), 44,549 test-window renewals (285
disputed), logistic regression scorer:

| Policy | saving per 1,000 renewals [95% CI] |
|---|---|
| Charge or skip (the `cbp evaluate` rule) | $46 [$17, $79] |
| **Intervention policy (four actions)** | **$100 [$50, $151]** |
| Perfect foresight (lower bound on cost) | $513 |
| Remind everyone | −$1,125 |
| Step-up everyone | −$4,765 |

The extra actions add **+$54 per 1,000 renewals (+$9 to +$97)** on the same score. Where it
comes from:

- **Reminders on forgotten subscriptions.** The policy charges every renewal scoring under 2%,
  reminds almost every one between 5% and 50% (and a quarter of those at 2–5%), and skips
  above 50% (see the figure in the report). 58 of the 110 forgotten-subscription
  disputes were reminded and 29 were avoided. Charge-or-skip can't touch these: at a 5–20%
  score, blocking a renewal costs more in false declines than the chargebacks it prevents.
  A reminder is cheap enough to send at those odds.
- **Skip is for the merchant's own mistakes.** All 27 "billed after cancelling" renewals score
  above 50% (the customer had asked to cancel) and are skipped. In production that is a
  billing bug to fix, not a model decision.
- **Step-up almost never pays on renewals.** A 15% abandonment rate applied to the 99% of
  renewals that would have paid costs far more than the fraud it stops, and stolen cards are
  rare on renewals (7 of 285 disputes) because most fraudsters burn the card within days.
  Step-up belongs on the initial purchase, not the renewal.
- **The coarse beliefs cost something.** The planner reminded 3 of the 7 stolen-card renewals,
  which does nothing: it believes 10% of fraud-coded disputes are avoided by a reminder,
  and can't tell a forgotten subscription filed as "fraud" from real fraud.

### How robust it is

The scenario table replays the *same* decisions in worlds where the assumptions are wrong:

| World | four actions add vs. charge-or-skip |
|---|---:|
| as assumed | +$54 |
| reminders half as effective | +$7 |
| reminder-induced cancellations ×3 (1% → 3%) | −$69 |

The whole edge rests on two numbers: how many forgotten subscribers cancel when reminded, and
how many happy customers do. The second matters more, because each one costs a full lifetime
value. Those are the two to measure before shipping, in that order.

## The short-history trap

On the default 18-month dataset, the training window (which must end 120 days before the test
window, see [backtest.md](backtest.md)) closes before any annual plan has renewed. The model
has never seen an annual renewal, and its scores for them are extrapolated from monthly ones:
on that data it predicts 5.4% for $149.99 renewals that are disputed 18.2% of the time.
Forgotten subscriptions live mostly on annual plans, so the policy can't find them and adds
nothing over charge-or-skip.

The report's per-price calibration table makes this visible, and `cbp intervene` prints a
caveat naming every price point with no training-window renewals. The general lesson: a model
that acts on an annual event needs at least one year plus the label gap of history before its
scores for that event mean anything.

## Measuring the effects for real

In production the world table is unknown, and this module's job becomes estimating it:

1. **Randomise a small slice.** Assign a few percent of renewals an action at random, with a
   logged propensity. Hold the rest on the policy.
2. **Estimate avoid and loss rates** per action and dispute category (and per plan, if the
   data supports it) from the random slice, with intervals. These replace `default_beliefs`.
3. **Evaluate any candidate policy off-policy** with inverse propensity weighting or a doubly
   robust estimator on the logged slice, instead of the simulator.

Some US state automatic-renewal laws already require a notice before longer-term renewals.
Where they apply, `remind` is not a choice for those plans, and the policy's action set for
them shrinks to the rest.

## Limitations

- **One renewal at a time.** Future renewals enter only through the lifetime-value term; a
  reminder that saves this dispute but loses next year's renewal is not modeled separately.
- **Independent draws.** A customer's response to a reminder is drawn fresh per renewal.
- **Step-up on merchant-initiated renewals** means bringing an off-session customer back to
  authenticate. Card-on-file renewals are normally exempt from strong customer authentication,
  which is why its abandonment rate is set high.
- **Small samples.** 285 disputed test renewals give intervals of about ±$50 per 1,000 renewals;
  `--customers` buys tighter ones.

## Code map

```
intervention/effects.py    actions, drivers, ActionResponse / ResponseModel, world and beliefs
intervention/policy.py     expected cost per action, cheapest action, CategoryMix, block rule
intervention/simulate.py   RenewalTruth (hidden drivers), realise(): counterfactual outcomes
intervention/run.py        run_intervention(): fit on training renewals, replay all policies
intervention/report.py     Markdown, JSON and figure
```
