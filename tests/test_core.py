"""explain, summary and what_if on DataFrames, including recovery of the pizza truth."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.api.types import is_numeric_dtype
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

import shap_lift as sl
from shap_lift import datasets

CONTROLS = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
TREATMENTS = ["push", "coupon", "campaign"]
COLUMNS = CONTROLS + TREATMENTS
MEDIATOR = ("push", "app_opens_30d")


@pytest.fixture(scope="module")
def pizza():
    return sl.datasets.make_pizza(4000)


@pytest.fixture(scope="module")
def lift(pizza):
    return sl.explain(pizza, "spend_30d", TREATMENTS, CONTROLS)


def model_frame(data, columns=COLUMNS):
    """The frame a model is promised: numbers as floats, everything else as category."""
    return data[columns].astype(
        {c: float if is_numeric_dtype(data[c]) else "category" for c in columns}
    )


def treated(data):
    return pd.DataFrame(
        {"push": data.push == 1, "coupon": data.coupon.notna(), "campaign": data.campaign.notna()}
    )


# ---- the Lift


def test_lift_adds_up_to_the_prediction(pizza, lift):
    assert isinstance(lift.model, HistGradientBoostingRegressor)
    assert_allclose(
        lift.base_values + lift.values.sum(axis=1), lift.model.predict(model_frame(pizza))
    )
    nothing = pizza.assign(push=0, coupon=np.nan, campaign=None)
    assert_allclose(lift.base_values, lift.model.predict(model_frame(nothing)))

    on = treated(pizza).to_numpy()
    assert (lift.values.to_numpy()[~on] == 0).all()  # exactly zero where off
    assert (lift.values.to_numpy()[on] != 0).mean() > 0.99

    assert lift.values.index.equals(pizza.index) and list(lift.values.columns) == TREATMENTS
    assert lift.base_values.index.equals(pizza.index)
    assert lift.data is pizza and lift.target == "spend_30d"
    assert lift.treatments == TREATMENTS and lift.controls == CONTROLS and lift.structure == []


def test_every_off_encoding():
    rng = np.random.default_rng(0)
    n = 500
    data = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "zero_int": rng.integers(0, 3, n),  # amount, 0 is off
            "nan_float": np.where(rng.random(n) < 0.5, rng.integers(1, 4, n), np.nan),
            "null_text": rng.choice(np.array(["a", "b", None], dtype=object), n),
            "flag": rng.random(n) < 0.5,  # bool, False is off
            "nullable": pd.array(rng.integers(0, 3, n), dtype="Int64"),  # 0 and <NA> are both off
            "category": pd.Categorical(
                rng.choice(np.array(["u", "v", None], dtype=object), n),
                categories=["u", "v", "never_used"],
            ),
        },
        index=rng.permutation(n) + 1000,
    )
    data.loc[data.index[::7], "nullable"] = pd.NA
    treatments = list(data.columns[1:])
    frames = []

    def model(frame):  # additive, so each treatment's lift is its own term
        frames.append(frame)
        return (
            frame.x
            + 2 * frame.zero_int
            + 3 * frame.nan_float.notna()
            + 5 * (frame.null_text == "a")
            + 7 * (frame.null_text == "b")
            + 11 * frame.flag
            + 13 * frame.nullable.fillna(0)
            + 17 * (frame.category == "u")
            + 19 * (frame.category == "v")
        )

    lift = sl.explain(data, None, treatments, ["x"], model=model)
    expected = pd.DataFrame(
        {
            "zero_int": 2.0 * data.zero_int,
            "nan_float": 3.0 * data.nan_float.notna(),
            "null_text": data.null_text.map({"a": 5.0, "b": 7.0}).fillna(0).astype(float),
            "flag": 11.0 * data.flag,
            "nullable": 13.0 * data.nullable.fillna(0).astype(float),
            "category": data.category.map({"u": 17.0, "v": 19.0}).astype(float).fillna(0),
        }
    )
    assert_allclose(lift.values, expected, atol=1e-12)
    assert (lift.values.to_numpy()[expected.to_numpy() == 0] == 0).all()  # exactly zero where off
    assert_allclose(lift.base_values, data.x, atol=1e-12)
    assert lift.values.index.equals(data.index)
    assert sl.summary(lift).treated.to_dict() == (expected != 0).sum().to_dict()

    # Every model call got the promised frame: floats, categories, and the right off value.
    for frame in frames:
        assert list(frame.columns) == ["x", *treatments]
        numbers = frame[["x", "zero_int", "nan_float", "flag", "nullable"]]
        assert (numbers.dtypes == "float64").all()
        assert list(frame.null_text.cat.categories) == ["a", "b"]
        assert list(frame.category.cat.categories) == ["u", "v", "never_used"]
        assert frame.zero_int.notna().all() and frame.flag.notna().all()  # off is written as 0
    assert any(frame.nullable.isna().any() for frame in frames)  # off is written as null


def test_binary_target_is_explained_as_a_probability(pizza):
    lift = sl.explain(pizza, "ordered_30d", TREATMENTS, CONTROLS)
    assert isinstance(lift.model, HistGradientBoostingClassifier)
    probability = lift.model.predict_proba(model_frame(pizza))[:, 1]
    assert_allclose(lift.base_values + lift.values.sum(axis=1), probability)
    assert lift.base_values.between(0, 1).all()
    assert "probability that ordered_30d is 1" in repr(lift)


# ---- models


def test_user_models_match_the_default_path(pizza, lift):
    own = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=0)
    own.fit(model_frame(pizza), pizza.spend_30d)
    estimator = sl.explain(pizza, None, TREATMENTS, CONTROLS, model=own)
    assert estimator.model is own and estimator.target is None
    assert_allclose(estimator.values, lift.values, atol=1e-9)
    assert_allclose(estimator.base_values, lift.base_values, atol=1e-9)

    function = sl.explain(pizza, None, TREATMENTS, CONTROLS, model=lambda f: lift.model.predict(f))
    assert_allclose(function.values, lift.values, atol=1e-12)
    assert function.pairs.equals(lift.pairs) and function.support.equals(lift.support)


def test_pipeline_fitted_on_raw_strings(pizza):
    raw = pizza[COLUMNS]
    pipeline = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), ["favorite", "campaign"]),
            remainder="passthrough",
        ),
        HistGradientBoostingRegressor(max_iter=30, random_state=0),
    ).fit(raw, pizza.spend_30d)
    lift = sl.explain(pizza, None, TREATMENTS, CONTROLS, model=pipeline)
    assert_allclose(lift.base_values + lift.values.sum(axis=1), pipeline.predict(raw))
    nothing = raw.assign(push=0, coupon=np.nan, campaign=raw.campaign.where(raw.campaign.isna()))
    assert_allclose(lift.base_values, pipeline.predict(nothing))
    assert sl.summary(lift).lift_per_treated.abs().min() > 0.5  # the campaign dummies are used


def test_fitted_model_explains_new_rows(pizza, lift):
    new = pizza.iloc[1000:1500]
    again = sl.explain(new, None, TREATMENTS, CONTROLS, model=lift.model)
    assert again.values.index.equals(new.index)
    assert_allclose(again.values, lift.values.iloc[1000:1500], atol=1e-12)
    assert_allclose(again.base_values, lift.base_values.iloc[1000:1500], atol=1e-12)


# ---- structure


def test_ordered_categories_reach_the_model_ordered():
    size = pd.Categorical(["s", "l", "s", "m"], categories=["s", "m", "l"], ordered=True)
    data = pd.DataFrame({"size": size, "push": [1, 0, 1, 1]})
    lift = sl.explain(data, None, ["push"], ["size"], model=lambda d: d.push + (d["size"] > "s"))
    assert_allclose(lift.base_values, [0, 1, 0, 1])
    assert_allclose(lift.values.push, [1, 0, 1, 1])


def test_mediator_is_dropped_so_lift_is_total(pizza, lift):
    listed = [*CONTROLS, "app_opens_30d"]
    held_fixed = sl.explain(pizza, "spend_30d", TREATMENTS, listed)
    total = sl.explain(pizza, "spend_30d", TREATMENTS, listed, structure=[MEDIATOR])
    assert held_fixed.controls == listed and held_fixed.notes == []
    assert total.controls == CONTROLS and total.structure == [MEDIATOR]
    assert "app_opens_30d" in total.notes[0] and "total effects" in total.notes[0]
    assert_allclose(total.values, lift.values, atol=1e-9)  # same as never listing it

    # Holding app opens fixed hides the part of the push that works through them.
    pushed = pizza.push == 1
    truth = pizza.true_lift_push[pushed].mean()
    assert abs(total.values.push[pushed].mean() - truth) < 1
    assert held_fixed.values.push[pushed].mean() < truth - 1.5


def test_structure_errors_and_harmless_edges(pizza, lift):
    listed = [*CONTROLS, "app_opens_30d"]
    with pytest.raises(ValueError, match="app_opens_30d"):  # a given model already uses it
        sl.explain(pizza, None, TREATMENTS, listed, model=lift.model, structure=[MEDIATOR])
    with pytest.raises(ValueError, match="feedback"):
        feedback = [MEDIATOR, ("app_opens_30d", "coupon")]
        sl.explain(pizza, "spend_30d", TREATMENTS, listed, structure=feedback)
    with pytest.raises(ValueError, match="feedback"):  # also through a column that is not listed
        feedback = [MEDIATOR, ("app_opens_30d", "mood"), ("mood", "coupon")]
        sl.explain(pizza, "spend_30d", TREATMENTS, listed, structure=feedback)
    with pytest.raises(ValueError, match="cycle"):
        cycle = [("push", "coupon"), ("coupon", "push")]
        sl.explain(pizza, None, TREATMENTS, CONTROLS, model=lift.model, structure=cycle)

    # A control caused by the target is dropped too.
    after_target = [("spend_30d", "app_opens_30d")]
    dropped = sl.explain(pizza.head(500), "spend_30d", TREATMENTS, listed, structure=after_target)
    assert dropped.controls == CONTROLS and len(dropped.notes) == 1

    # Edges among controls are stored and change nothing.
    edges = [("household", "avg_basket"), ("orders_90d", "app_user")]
    same = sl.explain(pizza, None, TREATMENTS, CONTROLS, model=lift.model, structure=edges)
    assert same.structure == edges and same.controls == CONTROLS
    assert_allclose(same.values, lift.values, atol=1e-12)


def test_ordered_credit_gives_the_cause_its_solo_lift(pizza, lift):
    edge = [("push", "coupon")]
    ordered = sl.explain(pizza, None, TREATMENTS, CONTROLS, model=lift.model, structure=edge)
    assert_allclose(ordered.base_values, lift.base_values, atol=1e-12)
    assert_allclose(ordered.values.sum(axis=1), lift.values.sum(axis=1), atol=1e-9)

    on = treated(pizza)
    both = on.push & on.coupon
    assert_allclose(ordered.values[~both], lift.values[~both], atol=1e-12)
    # With push and coupon only, push enters first: it gets what it would earn without the coupon.
    pair = both & ~on.campaign
    push_alone = sl.what_if(lift, coupon=None).values.push
    assert_allclose(ordered.values.push[pair], push_alone[pair], atol=1e-9)
    assert not np.allclose(ordered.values.push[pair], lift.values.push[pair])


# ---- support, pairs and notes


def test_support_flags_a_combination_that_was_never_observed():
    rng = np.random.default_rng(0)
    a = rng.random(600) < 0.5
    b = a & (rng.random(600) < 0.5)  # b is only ever given together with a
    data = pd.DataFrame({"x": rng.normal(size=600), "a": a, "b": b})
    lift = sl.explain(data, None, ["a", "b"], ["x"], model=lambda f: f.x + f.a + f.b + f.a * f.b)

    support = lift.support.set_index("combination")
    assert list(lift.support.columns) == ["combination", "rows", "evaluations", "thin"]
    assert set(support.index) == {"none", "a", "b", "a + b"}
    both = b.sum()
    assert support.rows.to_dict() == {
        "none": (~a).sum(),
        "a": (a & ~b).sum(),
        "b": 0,
        "a + b": both,
    }
    assert support.evaluations.to_dict() == {"none": 600, "a": a.sum(), "b": both, "a + b": both}
    assert support.thin.to_dict() == {"none": False, "a": False, "b": True, "a + b": False}
    assert lift.support.evaluations.is_monotonic_decreasing
    share = both / support.evaluations.sum()
    assert share > 0.05 and any(f"{share:.0%} of model calls" in note for note in lift.notes)

    # Synergy of the pair: 1 per row that has both, from f.a * f.b.
    assert lift.pairs.to_dict("records") == [
        {
            "treatment_a": "a",
            "treatment_b": "b",
            "rows_with_both": both,
            "synergy_per_row": pytest.approx(1),
            "total_synergy": pytest.approx(both),
        }
    ]


def test_notes_for_a_treatment_that_is_never_off_and_for_sampling():
    rng = np.random.default_rng(0)
    treatments = [f"t{i}" for i in range(10)]
    data = pd.DataFrame(rng.random((300, 10)) < 0.85, columns=treatments).assign(t0=True)
    data["x"] = rng.normal(size=300)
    weights = np.arange(1, 11)

    def model(frame):
        return frame.x + frame[treatments] @ weights + 2 * frame.t1 * frame.t2

    lift = sl.explain(data, None, treatments, ["x"], model=model)
    sampled = data[treatments].sum(axis=1) > 8
    assert sampled.sum() > 30 and (~sampled).sum() > 30
    assert any("t0 is never off" in note for note in lift.notes)
    assert any(f"{sampled.sum():,} rows" in note and "sampled" in note for note in lift.notes)
    assert_allclose(lift.base_values + lift.values.sum(axis=1), model(data.astype(float)))
    expected = data[treatments] * weights  # solo effects, plus half the synergy each for t1, t2
    expected[["t1", "t2"]] += (data.t1 & data.t2).to_numpy()[:, None]
    assert_allclose(lift.values[~sampled], expected[~sampled], atol=1e-9)

    # Pairs come from exactly computed rows only.
    pair = lift.pairs.set_index(["treatment_a", "treatment_b"]).loc[("t1", "t2")]
    assert pair.rows_with_both == (data.t1 & data.t2 & ~sampled).sum()
    assert pair.synergy_per_row == pytest.approx(2)


# ---- summary and what_if


def test_summary(pizza, lift):
    table = sl.summary(lift)
    assert table.index.name == "treatment" and set(table.index) == set(TREATMENTS)
    assert list(table.columns) == [
        "treated",
        "share_treated",
        "total_lift",
        "lift_per_treated",
        "p10",
        "p90",
        "share_of_lift",
    ]
    assert table.total_lift.is_monotonic_decreasing
    assert table.share_of_lift.sum() == pytest.approx(1)
    on = treated(pizza)
    for t in TREATMENTS:
        values = lift.values[t][on[t]]
        assert table.treated[t] == on[t].sum()
        assert table.share_treated[t] == pytest.approx(on[t].mean())
        assert table.total_lift[t] == pytest.approx(lift.values[t].sum())
        assert table.lift_per_treated[t] == pytest.approx(values.mean())
        assert table.p10[t] == pytest.approx(values.quantile(0.1))
        assert table.p90[t] == pytest.approx(values.quantile(0.9))


def test_summary_by(pizza, lift):
    by_favorite = sl.summary(lift, by="favorite")
    assert by_favorite.index.names == ["favorite", "treatment"]
    assert set(by_favorite.index.get_level_values(0)) == set(pizza.favorite)
    meat = pizza.favorite == "meat"
    block = by_favorite.loc["meat"]
    assert block.total_lift.is_monotonic_decreasing
    assert block.share_of_lift.sum() == pytest.approx(1)
    assert block.total_lift["coupon"] == pytest.approx(lift.values.coupon[meat].sum())
    assert block.treated["coupon"] == (meat & pizza.coupon.notna()).sum()
    assert by_favorite.total_lift.sum() == pytest.approx(sl.summary(lift).total_lift.sum())

    # Few unique numbers are levels, many are cut into quartiles.
    assert set(sl.summary(lift, by="household").index.get_level_values(0)) == {1, 2, 3, 4, 5}
    quartiles = sl.summary(lift, by="avg_basket")
    assert quartiles.index.get_level_values(0).nunique() == 4
    assert quartiles.treated.groupby("treatment").sum().to_dict() == treated(pizza).sum().to_dict()

    # A campaign column reports its own levels.
    by_campaign = sl.summary(lift, by="campaign")
    campaigns = {"meat_feast", "veggie_garden", "family_night"}
    assert set(by_campaign.index.get_level_values(0)) == campaigns
    assert (by_campaign.xs("campaign", level="treatment").share_treated == 1).all()
    matched = (pizza.campaign == "meat_feast").to_numpy()
    assert by_campaign.loc[("meat_feast", "campaign"), "lift_per_treated"] == pytest.approx(
        lift.values.campaign[matched].mean()
    )


def test_what_if(pizza, lift):
    before = lift.values.copy()
    everyone = sl.what_if(lift, coupon=5)
    scenario = model_frame(pizza.assign(coupon=5.0))
    assert_allclose(
        everyone.base_values + everyone.values.sum(axis=1), lift.model.predict(scenario)
    )
    assert_allclose(everyone.base_values, lift.base_values, atol=1e-12)  # same do-nothing rows
    assert (everyone.data.coupon == 5).all()
    assert sl.summary(everyone).treated["coupon"] == len(pizza)
    assert everyone.model is lift.model and everyone.controls == CONTROLS

    nobody = sl.what_if(lift, coupon=None)
    assert (nobody.values.coupon == 0).all()
    assert_allclose(
        nobody.base_values + nobody.values.sum(axis=1),
        lift.model.predict(model_frame(pizza.assign(coupon=np.nan))),
    )

    # Support still counts the rows of the original data.
    everything = sl.what_if(lift, push=1, coupon=10, campaign="meat_feast")
    observed = lift.support.set_index("combination").rows
    scenario = everything.support.set_index("combination")
    assert scenario.rows.to_dict() == observed.to_dict()
    assert (scenario.evaluations == len(pizza)).all()
    no_push = sl.what_if(lift, push=0).support.set_index("combination")
    assert not no_push.index.str.contains("push").any()
    assert no_push.rows.to_dict() == observed[no_push.index].to_dict()

    assert lift.data is pizza and lift.values.equals(before)  # the original is untouched
    with pytest.raises(ValueError, match="campaign has a value"):
        sl.what_if(lift, campaign="meet_feast")  # a typo must not pass as "no campaign"


def test_report(pizza, lift):
    report = repr(lift)
    for phrase in [
        "Conditional lift of push, coupon, campaign",
        "4,000 rows",
        "lift_per_treated",
        "Strongest synergy: ",
        "no unmeasured confounding given the controls",
        "plausible for the row",
        "controls measured before treatment",
        "no interference",
    ]:
        assert phrase in report
    listed = [*CONTROLS, "app_opens_30d"]
    noted = sl.explain(pizza.head(500), "spend_30d", TREATMENTS, listed, structure=[MEDIATOR])
    assert "Note: Left ['app_opens_30d'] out of the model" in repr(noted)


# ---- the pizza simulator


def test_pizza_truth_is_consistent():
    pizza = sl.datasets.make_pizza(3000, seed=1)
    assert pizza.equals(sl.datasets.make_pizza(3000, seed=1))
    assert list(pizza.columns) == [
        *COLUMNS,
        "app_opens_30d",
        "spend_30d",
        "ordered_30d",
        "true_baseline",
        "true_lift",
        "true_lift_push",
        "true_lift_coupon",
        "true_lift_campaign",
        "true_p_baseline",
        "true_p_lift",
        "true_p_lift_push",
        "true_p_lift_coupon",
        "true_p_lift_campaign",
    ]
    on = treated(pizza)
    for prefix in ["true_", "true_p_"]:
        parts = pizza[[prefix + "lift_" + t for t in TREATMENTS]]
        assert_allclose(parts.sum(axis=1), pizza[prefix + "lift"], atol=1e-12)
        assert (parts.to_numpy()[~on.to_numpy()] == 0).all()
    assert pizza.true_p_baseline.between(0, 1).all()
    assert set(pizza.ordered_30d) == {0, 1} and set(pizza.coupon.dropna()) == {2, 5, 10}

    # Noise averages out around the expected outcomes.
    expected = pizza.true_baseline + pizza.true_lift
    assert abs((pizza.spend_30d - expected).mean()) < 4 * pizza.spend_30d.std() / np.sqrt(3000)
    assert abs((pizza.ordered_30d - pizza.true_p_baseline - pizza.true_p_lift).mean()) < 0.03
    # A push earns about 4 app opens.
    opens = pizza.app_opens_30d - 2 - 0.5 * pizza.orders_90d - 3 * pizza.app_user
    extra = opens[pizza.push == 1].mean() - opens[pizza.push == 0].mean()
    assert extra == pytest.approx(4, abs=0.5)


def test_pizza_assignment_is_confounded_unless_randomized():
    confounded = sl.datasets.make_pizza()
    randomized = sl.datasets.make_pizza(randomized=True)
    assert confounded.push.corr(confounded.orders_90d) > 0.3
    assert confounded.coupon.notna().corr(confounded.orders_90d) < -0.3
    assert abs(randomized.push.corr(randomized.orders_90d)) < 0.03
    assert abs(randomized.coupon.notna().corr(randomized.orders_90d)) < 0.03


@pytest.mark.parametrize("randomized", [False, True])
def test_oracle_model_returns_the_true_lift(randomized):
    # Hand explain() the function that generated the data: it must return the truth columns.
    pizza = sl.datasets.make_pizza(3000, randomized=randomized)
    for model, prefix in [
        (datasets._pizza_spend, "true_"),
        (datasets._pizza_order_probability, "true_p_"),
    ]:
        lift = sl.explain(pizza, None, TREATMENTS, CONTROLS, model=model)
        truth = pizza[[prefix + "lift_" + t for t in TREATMENTS]]
        assert_allclose(lift.values, truth, rtol=0, atol=1e-9)
        assert_allclose(lift.base_values, pizza[prefix + "baseline"], rtol=0, atol=1e-9)
        assert lift.notes == []


def test_default_model_recovers_lift_from_confounded_data():
    pizza = sl.datasets.make_pizza()
    lift = sl.explain(pizza, "spend_30d", TREATMENTS, CONTROLS)
    table = sl.summary(lift)
    on = treated(pizza)
    for t in TREATMENTS:
        truth = pizza["true_lift_" + t][on[t]]
        assert table.lift_per_treated[t] == pytest.approx(truth.mean(), abs=0.75)
        assert np.corrcoef(lift.values[t][on[t]], truth)[0, 1] > 0.6

    # Coupons went to lapsed customers, so the raw comparison gets the sign wrong.
    naive = pizza.spend_30d[on.coupon].mean() - pizza.spend_30d[~on.coupon].mean()
    assert naive < -2 and table.lift_per_treated["coupon"] > 2
