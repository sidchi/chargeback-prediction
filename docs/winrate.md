# Representment win rate: should we fight this dispute?

`cbp winrate` answers the question the evidence assembler leaves open. The assembler
([representment.md](representment.md)) says how complete a packet is; this says what a packet
is *worth*, and whether fighting beats accepting the loss once fees are counted.

```bash
uv run cbp generate --customers 20000 --days 1095     # ~2,600 disputes
uv run cbp winrate                                    # writes artifacts/winrate/
uv run cbp winrate --model gbm --packet-cost 25 --representment-fee 0
```

The committed report ([winrate/report.md](winrate/report.md), machine-readable
[winrate.json](winrate/winrate.json)) uses the dataset above.

> All data is synthetic, and so are the issuer rulings. Absolute win rates and dollars are not a
> forecast for any real merchant; the comparison between policies is the result.

## The decision rule

The network debits a disputed amount at once. The merchant accepts (the debit stands) or fights.
The chargeback fee is charged either way, so it drops out:

```
accept:  0
fight:   P(win) · recovery · amount − (analyst cost + representment fee)
```

Fight when `P(win) > fight cost / (recovery · amount)`. The bar depends on the amount: with the
defaults (USD 22 per fight) it is 88% at a USD 25 dispute, 22% at USD 100 and 4% at USD 500. A
flat "fight everything over USD X" cuts at one point on that curve and is wrong on both sides of
it. `decide(p_win, amount_cents)` returns the call with its break-even and expected value.

## Synthetic outcomes (`winrate/outcomes.py`)

The dataset holds disputes but not what happened when someone responded, so a **separate seeded
pass** draws rulings. It is not part of `generate()`: the generator's random stream is untouched,
so every existing seed, test and report reproduces exactly.

Each dispute gets a hidden win probability from a logistic model of the reason code, each
exhibit's status (found, weak, missing, or to be attached by the analyst, who succeeds 80% of the
time), adverse facts, the amount, and two things the win-rate model never sees: the dispute's
ground-truth friendly-fraud label and issuer noise. Making the generator richer than the model
keeps the evaluation honest: a model that could recover the generating function would flatter
itself. The coefficients are illustrative, not network statistics.

Two outcomes are drawn per dispute:

* **would_win**: the potential ruling had the merchant fought. It exists for every dispute and
  is what lets policies be compared on the same cases. Production never observes it for disputes
  it accepted.
* **won**: observed only where the historical rule fought, which looked at the packet's
  readiness alone (95% for ready packets, 90% needing attachments, 60% weak, 15% for packets with
  an adverse fact).

## Why training on fights only is safe here, and when it is not

A model fitted only to fought disputes inherits the historical rule's selection. Here the rule
depends only on readiness, which is a function of the model's features, so the missing outcomes
are missing at random given the features, and the fitted probabilities are unbiased. That needs
**positivity**: every readiness level was fought sometimes. The 15% exploration rate on
"do not represent" packets is what gives the model any data on them, and the report prints the
fought counts per readiness so the assumption can be checked. It also compares calibration on
the fought subset with calibration on every dispute.

It breaks if the real rule used something the packet does not record (an analyst's hunch about
the customer), or never fought some class of case. Then the honest fix is to fight a random
sample on purpose.

## Features and model

`featurize(packet)` builds a 73-column row from the packet alone: reason code, log amount, adverse
fact count, readiness, the share of required exhibits found, how many are weak or missing, and
one-hot status per exhibit kind. Nothing is read from the ground truth, and whether the analyst
will attach the external exhibits is deliberately not a feature: the decision comes before that
work. The model is the project's regularised logistic regression (or gradient boosting with
`--model gbm`), un-reweighted so the probabilities can be multiplied by dollars.

## Evaluation

* **Time split.** The earliest 70% of disputes by filing date train, the rest test. Only fights
  whose ruling arrived *before the cutoff* are labels: a dispute filed earlier but decided later
  is not yet known at the cutoff, so it is left out and counted in the report.
* **Probability quality** against the potential outcome of every test dispute: log loss, Brier,
  AUC, calibration error, and (because the data is synthetic) the gap to the true probability. The
  baselines are the reason-code win rate and the overall win rate.
* **Policies**, priced with realised rulings in dollars per 1,000 disputes with percentile
  bootstrap intervals, and each policy's difference from the model policy on the same resampled
  disputes (paired): accept all, fight all, fight unless the packet has an adverse fact, expected
  value from the reason-code rate, expected value from the model, and perfect foresight.

On the committed data the model's policy nets about USD 11.9k per 1,000 disputes against 3.4k
for fighting everything, and about 1k more than the reason-code rate card, with a paired
interval that excludes zero. Perfect foresight is 4.6k above the model: the gap is mostly issuer
noise nobody can predict.

## Limits

* Rulings are simulated. A real deployment would fit on its own history, where the selection
  question above is the first thing to check.
* The economics are illustrative defaults; `--packet-cost` and `--representment-fee` take yours.
  Pre-arbitration, arbitration fees and partial recoveries are out of scope.
* The model does not know about a customer's other disputes or the network's current rules, only
  what the packet contains.
