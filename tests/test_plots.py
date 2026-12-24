"""Every chart draws the numbers of the Lift, for amounts and for probabilities."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import shap_lift as sl

CONTROLS = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
TREATMENTS = ["push", "coupon", "campaign"]


@pytest.fixture(scope="module", params=["spend_30d", "ordered_30d"])
def lift(request):
    return sl.explain(sl.datasets.make_pizza(3_000), request.param, TREATMENTS, CONTROLS)


def scale(lift):
    return 100 if lift.target == "ordered_30d" else 1


def test_every_chart_renders_and_leaves_no_open_figure(lift, tmp_path):
    treated = int(np.flatnonzero((lift.values != 0).any(axis=1))[0])
    figures = [
        sl.plots.bar(lift),
        sl.plots.swarm(lift),
        sl.plots.swarm(lift, color="household"),
        sl.plots.waterfall(lift, treated),
        sl.plots.scatter(lift, "coupon", "avg_basket"),
        sl.plots.scatter(lift, "campaign", "favorite"),
        sl.plots.scatter(lift, "push", "household"),
        sl.plots.dose(lift, "coupon"),
        sl.plots.synergy(lift),
        sl.plots.segments(lift, "avg_basket"),
        sl.plots.segments(lift, "campaign"),
    ]
    for i, figure in enumerate(figures):
        figure.savefig(tmp_path / f"{i}.png", dpi=50)
    assert plt.get_fignums() == []


def test_bar_draws_the_summary(lift):
    left, right = sl.plots.bar(lift).axes
    expected = sl.summary(lift).iloc[::-1]
    np.testing.assert_allclose([b.get_width() for b in left.patches], expected.total_lift)
    dots = right.collections[1].get_offsets()[:, 0]
    np.testing.assert_allclose(dots, expected.lift_per_treated * scale(lift))


def test_waterfall_ends_at_the_prediction(lift):
    row = int(np.flatnonzero((lift.values != 0).all(axis=1))[0])
    bars = sl.plots.waterfall(lift, row).axes[0].patches
    base = lift.base_values.iloc[row] * scale(lift)
    end = base + lift.values.iloc[row].sum() * scale(lift)
    assert bars[-1].get_x() == pytest.approx(base)  # the top bar starts at doing nothing
    assert bars[0].get_x() + bars[0].get_width() == pytest.approx(end)
    for lower, upper in zip(bars, bars[1:], strict=False):  # each bar starts where the last ended
        assert lower.get_x() == pytest.approx(upper.get_x() + upper.get_width())


def test_dose_is_the_average_what_if(lift):
    rows = lift.data.sample(500, random_state=0)
    line = [x for x in sl.plots.dose(lift, "coupon").axes[0].lines if len(x.get_xdata()) == 4][-1]
    np.testing.assert_allclose(line.get_xdata(), [0, 2, 5, 10])
    for amount, drawn in zip(line.get_xdata(), line.get_ydata(), strict=True):
        everyone = sl.what_if(lift, coupon=amount).values.coupon
        assert drawn == pytest.approx(everyone[rows.index].mean() * scale(lift))


def test_untreated_row_has_no_waterfall(lift):
    row = int(np.flatnonzero((lift.values == 0).all(axis=1))[0])
    with pytest.raises(ValueError, match="received no treatment"):
        sl.plots.waterfall(lift, row)


def explain_simple(y, model=None, **treatments):
    """A Lift on 600 rows with the given treatments and one control with gaps."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=600), **treatments}).assign(y=y)
    data.loc[data.index % 3 == 0, "x"] = np.nan
    return sl.explain(data, "y", list(treatments), ["x"], model=model)


def test_headline_follows_the_sign():
    a, b = np.arange(600) % 2, np.arange(600) // 2 % 2
    figure = sl.plots.bar(explain_simple(None, lambda d: 0.1 * d.b - 5 * d.a, a=a, b=b))
    assert figure.texts[0].get_text() == "a lowers y the most in total and per treated row"


def test_additive_model_has_no_synergy():
    a, b = np.arange(600) % 2, np.arange(600) // 2 % 2
    figure = sl.plots.synergy(explain_simple(None, lambda d: 0.1 * d.b + 0.7 * d.a, a=a, b=b))
    assert figure.texts[0].get_text() == "The treatments neither help nor hurt each other"
    assert all(bar.get_width() == 0 for bar in figure.axes[0].patches)


def test_negative_amounts_are_drawn_in_order():
    price = np.random.default_rng(1).normal(0, 5, 600)
    axes = sl.plots.dose(explain_simple(None, lambda d: -2 * d.price, price=price), "price").axes
    mean = [line for line in axes[0].lines if line.get_marker() == "o"][0]
    assert (np.diff(mean.get_xdata()) > 0).all()
    np.testing.assert_allclose(mean.get_ydata(), -2 * mean.get_xdata())


def test_missing_controls_and_untreated_scenarios_draw():
    lift = explain_simple(None, lambda d: d.a * 1.0, a=np.arange(600) % 2)
    dots = sl.plots.swarm(lift, color="x").axes[0].collections[0]
    assert len(dots.get_offsets()) == 300  # rows with a missing color are still there
    sl.plots.scatter(lift, "a", "x")
    sl.plots.swarm(sl.what_if(lift, a=None))
