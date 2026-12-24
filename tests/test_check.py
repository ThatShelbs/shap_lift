"""check() against the known truth, and against a model that is known to be wrong."""

import numpy as np
import pandas as pd
import pytest

import shap_lift as sl
from shap_lift.datasets import _pizza_spend

CONTROLS = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
TREATMENTS = ["push", "coupon", "campaign"]


def true_lifts(pizza):
    """What the bundle, and each treatment on top of the others, did for the rows that got it."""
    got = {
        "push": pizza.push == 1,
        "coupon": pizza.coupon.notna(),
        "campaign": pizza.campaign.notna(),
    }
    off = {"push": 0, "coupon": np.nan, "campaign": None}
    observed = _pizza_spend(pizza)
    anything = got["push"] | got["coupon"] | got["campaign"]
    truth = {"all treatments": pizza.true_lift[anything].mean()}
    for t in TREATMENTS:
        truth[t] = (observed - _pizza_spend(pizza.assign(**{t: off[t]})))[got[t]].mean()
    return truth


def test_robust_estimate_is_close_to_the_truth():
    pizza = sl.datasets.make_pizza(20_000, seed=1)
    table = sl.check(sl.explain(pizza, "spend_30d", TREATMENTS, CONTROLS))
    for name, truth in true_lifts(pizza).items():
        error = (table.high[name] - table.low[name]) / 2 / 1.96
        assert abs(table.robust_lift[name] - truth) < 3 * error


def test_model_that_misses_the_lift_is_caught():
    pizza = sl.datasets.make_pizza(10_000)

    def half_blind(rows):  # knows the baseline but only half of every effect
        nothing = rows.assign(push=0.0, coupon=np.nan, campaign=None)
        return (_pizza_spend(rows) + _pizza_spend(nothing)) / 2

    wrong = sl.explain(pizza, "spend_30d", TREATMENTS, CONTROLS, model=half_blind)
    assert not sl.check(wrong).agrees.any()


def test_no_comparison_group():
    pizza = sl.datasets.make_pizza(4_000)
    pizza["push"] = 1  # everyone got it
    pizza.loc[pizza.student == 1, "coupon"] = 5.0  # every student got it
    table = sl.check(sl.explain(pizza, "spend_30d", TREATMENTS, CONTROLS))
    assert np.isnan(table.robust_lift["push"])
    assert table.no_comparison["coupon"] > 0.2
    assert table.no_comparison["campaign"] < 0.01


def test_check_needs_observed_outcomes():
    pizza = sl.datasets.make_pizza(1_000)
    lift = sl.explain(pizza, "spend_30d", TREATMENTS, CONTROLS)
    with pytest.raises(ValueError, match="observed outcomes"):
        sl.check(sl.what_if(lift, push=1))


def coin_flip(target):
    """2,000 rows where treatment t raises a yes/no outcome from 40% to 60%."""
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, 2_000)
    yes = rng.random(2_000) < 0.4 + 0.2 * t
    return pd.DataFrame({"x": rng.normal(size=2_000), "t": t, "y": target(yes)})


def test_check_uses_the_units_of_the_model():
    data = coin_flip(lambda yes: 100.0 * yes)
    lift = sl.explain(data, "y", ["t"], ["x"], model=lambda d: 40 + 20 * d.t)
    assert sl.check(lift).robust_lift["t"] == pytest.approx(20, abs=7)


def test_yes_no_category_target():
    data = coin_flip(lambda yes: pd.Categorical(np.where(yes, "yes", "no")))
    lift = sl.explain(data, "y", ["t"], ["x"])
    assert "the probability that y is yes" in repr(lift)
    assert sl.check(lift).robust_lift["t"] == pytest.approx(0.2, abs=0.07)


def test_missing_outcomes_are_refused():
    data = coin_flip(lambda yes: np.where(np.arange(2_000) % 2, yes, np.nan))
    lift = sl.explain(data, "y", ["t"], ["x"], model=lambda d: 0.4 + 0.2 * d.t)
    with pytest.raises(ValueError, match="missing values"):
        sl.check(lift)
