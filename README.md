# shap-lift

**SHAP for treatments.** You sent a push, a coupon and a campaign. The customer bought. `shap-lift` tells you how much each one added over doing nothing, customer by customer.

![shap-lift against a naive comparison and the truth](https://raw.githubusercontent.com/ThatShelbs/shap_lift/main/images/01_naive_vs_lift.png)

## Install

```
pip install shap-lift
```

Needs Python 3.11 or newer and pandas 3 or newer.

## Quickstart

```python
import shap_lift as sl

pizza = sl.datasets.make_pizza()  # 20,000 simulated customers with known true lifts

lift = sl.explain(
    pizza,
    target="spend_30d",
    treatments=["push", "coupon", "campaign"],
    controls=["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"],
)

print(lift)  # a short report
sl.plots.bar(lift).savefig("lift.png")  # which treatment did the most
sl.plots.waterfall(lift, row=0).savefig("row.png")  # one customer
sl.what_if(lift, coupon=5)  # what if everybody got $5 off?
sl.check(lift)  # a second opinion
```

## How it differs from SHAP

[SHAP](https://github.com/shap/shap) splits a prediction among all features, starting from the average prediction. `shap-lift` splits a *lift* among your *treatments*, starting from the same row with every treatment switched off. A row that got nothing has a lift of exactly zero.

For every row, `lift.base_values + lift.values.sum(axis=1)` equals the model's prediction.

## Your columns

| Role | What it is | Examples |
|---|---|---|
| Controls | what you knew before you acted | tenure, region, past spend |
| Treatments | what you did | a push (0 or 1), a discount (an amount), a campaign (a name) |
| Target | what you care about | revenue (a number), churn (yes or no) |

- A number counts as "no treatment" when it is 0 or missing. A name counts as "no treatment" when it is missing.
- A target with two values gives lift in probability. Anything else gives lift in the target's own unit.
- By default a gradient boosting model is fitted for you. Pass `model=` to use your own.

## Causal structure

The default structure is simple: controls influence the treatments and the target, treatments influence the target. Add (cause, effect) pairs when you know more:

```python
sl.explain(..., structure=[("push", "app_opens_30d")])  # app opens come after the push
sl.explain(..., structure=[("push", "coupon")])  # the push comes before the coupon
```

The first keeps a mediator out of the model, so the lift is the total effect. The second hands out credit in causal order.

## What it assumes

The numbers are causal only if

1. the controls cover everything that drives both the treatments and the target,
2. similar rows exist with and without each combination of treatments,
3. every control was measured before the treatments,
4. treating one row does not affect another.

`lift.notes`, `lift.support` and `sl.check` test the second. Nothing in the data can test the first. [Notebook 5](https://github.com/ThatShelbs/shap_lift/blob/main/notebooks/05_can_you_trust_it.ipynb) shows what goes wrong when it fails.

## Learn it

| Notebook | You will learn |
|---|---|
| [1. Which Promo Earned It?](https://github.com/ThatShelbs/shap_lift/blob/main/notebooks/01_which_promo_earned_it.ipynb) | the basics, on data with known answers |
| [2. The Do-Nothing Game](https://github.com/ThatShelbs/shap_lift/blob/main/notebooks/02_the_do_nothing_game.ipynb) | Shapley values by hand, synergy, SHAP compared |
| [3. A Real Experiment](https://github.com/ThatShelbs/shap_lift/blob/main/notebooks/03_a_real_experiment.ipynb) | a 64,000 customer e-mail test, and who responds |
| [4. Dose and Structure](https://github.com/ThatShelbs/shap_lift/blob/main/notebooks/04_dose_and_structure.ipynb) | amounts, mediators, order of credit |
| [5. Can You Trust It?](https://github.com/ThatShelbs/shap_lift/blob/main/notebooks/05_can_you_trust_it.ipynb) | checks, blind spots, speed |

The [html folder](https://github.com/ThatShelbs/shap_lift/tree/main/html) holds the same notebooks as single files that open in any browser.

## Speed

A row with *m* treatments needs 2^m predictions, so cost follows what rows received and not how many treatments exist. Above 8 treatments on one row, values are sampled. From a clone, `uv run python benchmarks/speed.py` measures it on your machine. If other programs keep the machine busy, set `OMP_NUM_THREADS=1`: the model's threads can stall when they compete for cores.

## Develop

From a clone of [the repository](https://github.com/ThatShelbs/shap_lift):

```
uv sync
uv run pytest
```

[AGENTS.md](https://github.com/ThatShelbs/shap_lift/blob/main/AGENTS.md) has the repository map and the working rules, for people and coding agents alike. MIT license.
