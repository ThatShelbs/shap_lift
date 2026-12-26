"""The default model against two real randomized experiments (downloads about 700 KB once)."""

import pytest

import shap_lift as sl


def test_hillstrom_matches_the_experiment():
    shop = sl.datasets.load_hillstrom()
    controls = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
    lift = sl.explain(shop, "visit", ["email"], controls)
    visits = shop.groupby(shop.email.fillna("none")).visit.mean()
    estimate = sl.summary(lift, by="email").lift_per_treated
    for name in ["mens", "womens"]:
        assert estimate[name, "email"] == pytest.approx(visits[name] - visits["none"], abs=0.01)


def test_thornton_matches_the_experiment():
    people = sl.datasets.load_thornton()
    assert len(people) == 2825
    controls = ["distance", "age", "hiv2004", "village"]
    lift = sl.explain(people, "got_results", ["cash"], controls)
    rate = people.groupby(people.cash > 0).got_results.mean()
    estimate = sl.summary(lift).lift_per_treated["cash"]
    assert estimate == pytest.approx(rate[True] - rate[False], abs=0.05)
