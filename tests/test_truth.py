"""Truth tests: every number re-derived from first principles through the public API.

The reference in this file never touches shap_lift.game. It writes each coalition of a row's
active treatments out as a real DataFrame row, asks the model, and walks every allowed ordering
of the players. It is slow and obvious on purpose.
"""

import dataclasses
import inspect
from collections import Counter
from itertools import combinations, permutations
from math import factorial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.api.types import is_numeric_dtype
from pandas.testing import assert_frame_equal
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import shap_lift as sl
from shap_lift import datasets

CONTROLS = ["age", "visits", "region"]
KINDS = ["bool", "binary", "amount_nan", "amount_zero", "amount_mixed", "text", "categorical"]
INDEXES = ["default", "shuffled", "labels", "dates", "duplicates", "multi"]
SUMMARY_COLUMNS = [
    "treated",
    "share_treated",
    "total_lift",
    "lift_per_treated",
    "p10",
    "p90",
    "share_of_lift",
]


# ---- random data and random models


def random_frame(rng, n, kinds, share_on=None):
    """Three controls (with some nulls) and one treatment column per entry of `kinds`."""
    data = pd.DataFrame(
        {
            "age": np.where(rng.random(n) < 0.1, np.nan, rng.normal(40, 10, n).round(1)),
            "visits": rng.integers(0, 6, n),
            "region": rng.choice(np.array(["north", "south", "east", None], dtype=object), n),
        }
    )
    for j, kind in enumerate(kinds):
        on = rng.random(n) < (rng.uniform(0.2, 0.9) if share_on is None else share_on)
        amount = rng.choice([2.0, 5.0, 10.0, 25.0], n)
        name = np.where(on, rng.choice(np.array(["a", "b", "c"], dtype=object), n), None)
        data[f"t{j}_{kind}"] = {
            "bool": on,
            "binary": on.astype(int),
            "amount_nan": np.where(on, amount, np.nan),
            "amount_zero": np.where(on, amount, 0).astype(int),
            "amount_mixed": np.where(on, amount, rng.choice([0, np.nan], n)),  # both kinds of off
            "text": name,
            "categorical": pd.Categorical(name, categories=["c", "a", "b", "unused"]),
        }[kind]
    return data


def random_index(kind, n, rng):
    return {
        "default": pd.RangeIndex(n),
        "shuffled": pd.Index(rng.permutation(n)),
        "labels": pd.Index([f"id{i}" for i in rng.permutation(n)], name="customer"),
        "dates": pd.date_range("2026-01-01", periods=n)[rng.permutation(n)],
        "duplicates": pd.Index(rng.integers(0, 3, n)),
        "multi": pd.MultiIndex.from_arrays(
            [rng.integers(0, 3, n), rng.permutation(n)], names=["store", "customer"]
        ),
    }[kind]


def random_model(seed, columns, pairwise_only=False):
    """A random nonlinear function of a model frame.

    Every pair of columns interacts. Unless pairwise_only, there is also a three-way product
    and a sine of everything. A null and a zero give different answers, so the value written
    into a switched-off cell matters.
    """
    rng = np.random.default_rng(seed)
    d = len(columns)
    scale, null, level = rng.normal(size=d), rng.normal(size=d), rng.normal(size=(d, 8))
    a, b = rng.normal(size=d), np.triu(rng.normal(size=(d, d)), 1)

    def f(frame):
        Z = np.empty((len(frame), d))
        for j, c in enumerate(columns):
            if is_numeric_dtype(frame[c]):
                x = frame[c].to_numpy(float)
                Z[:, j] = np.where(np.isnan(x), null[j], np.tanh(scale[j] * x / 10))
            else:  # a category column: the effect of a level depends on its name
                names = frame[c].cat.categories
                effect = np.array([level[j, sum(map(ord, s)) % 8] for s in names] + [null[j]])
                Z[:, j] = effect[frame[c].cat.codes]  # code -1 is null, the last entry
        y = Z @ a + np.einsum("ni,ij,nj->n", Z, b, Z)
        if not pairwise_only:
            y += np.sin(Z.sum(1)) + 2 * Z[:, -3:].prod(1)
        return y

    return f


# ---- the reference: roles, coalition rows, orderings


def is_on(data, treatments):
    """(rows, treatments) booleans. A number or bool is off when null or 0, text when null."""
    on = np.empty((len(data), len(treatments)), bool)
    for j, t in enumerate(treatments):
        on[:, j] = data[t].notna()
        if is_numeric_dtype(data[t]):
            on[:, j] &= data[t].to_numpy(float, na_value=0) != 0
    return on


def labels(on, treatments):
    """The name of each row's on/off combination, such as "push + coupon" or "none"."""
    names = np.array(treatments)
    return [" + ".join(names[row]) or "none" for row in on]


def model_frame(data, treatments, controls, observed=None):
    """What a model is promised: numbers as floats, everything else as category dtype.

    The column types, category levels and off values come from `observed`, the data the
    model learned from. That is `data` itself except in a what-if. Every off cell of a number
    treatment holds the column's one off value: null if the observed column has nulls, else 0.
    """
    observed = data if observed is None else observed
    out = pd.DataFrame(index=range(len(data)))
    for c in controls + treatments:
        if is_numeric_dtype(observed[c]):
            out[c] = data[c].to_numpy(float, na_value=np.nan)
            if c in treatments:
                off = np.nan if observed[c].isna().any() else 0.0
                out[c] = out[c].where(out[c].notna() & (out[c] != 0), off)
        else:
            dtype = observed[c].dtype
            if not isinstance(dtype, pd.CategoricalDtype):
                dtype = pd.CategoricalDtype(sorted(observed[c].dropna().unique()))
            out[c] = pd.Categorical(data[c], dtype=dtype)
    return out


def game_values(f, data, treatments, controls, observed=None):
    """v[i][S]: the model's answer for row i with only the treatments in S left on.

    S is a frozenset of treatment positions out of the row's active treatments. A switched-off
    cell becomes null when the observed column has nulls or is not a number, else 0, the
    value model_frame already wrote into the cells that were off to begin with.
    """
    observed = data if observed is None else observed
    on = is_on(data, treatments)
    calls = [
        (i, frozenset(S))
        for i in range(len(data))
        for size in range(on[i].sum() + 1)
        for S in combinations(np.flatnonzero(on[i]).tolist(), size)
    ]
    rows = model_frame(data, treatments, controls, observed).iloc[[i for i, _ in calls]]
    rows = rows.reset_index(drop=True)
    for j, t in enumerate(treatments):
        switched_off = np.array([on[i, j] and j not in S for i, S in calls])
        null_off = not is_numeric_dtype(observed[t]) or observed[t].isna().any()
        rows[t] = rows[t].where(~switched_off, np.nan if null_off else 0.0)

    v = [{} for _ in range(len(data))]
    for (i, S), answer in zip(calls, np.asarray(f(rows), float), strict=True):
        v[i][S] = answer
    return v, on


def closure(edges, treatments):
    """Every (cause, effect) pair of treatment positions, following chains of edges."""
    reach = {(a, b) for a, b in edges if a in treatments and b in treatments}
    while longer := {(a, d) for a, b in reach for c, d in reach if b == c} - reach:
        reach |= longer
    return [(treatments.index(a), treatments.index(b)) for a, b in reach]


def shapley_by_orderings(v, on, before=()):
    """Average each player's marginal contribution over every allowed ordering."""
    phi = np.zeros(on.shape)
    for i in range(len(on)):
        players = np.flatnonzero(on[i]).tolist()
        orders = [
            order
            for order in permutations(players)
            if all(order.index(a) < order.index(b) for a, b in before if on[i, a] and on[i, b])
        ]
        for order in orders:
            S = frozenset()
            for j in order:
                phi[i, j] += (v[i][S | {j}] - v[i][S]) / len(orders)
                S = S | {j}
    return phi


def shapley_by_subsets(v, on):
    """The textbook subset formula. Used where there are too many orderings to walk."""
    phi = np.zeros(on.shape)
    for i in range(len(on)):
        players = np.flatnonzero(on[i]).tolist()
        m = len(players)
        for j in players:
            others = [p for p in players if p != j]
            for size in range(m):
                weight = factorial(size) * factorial(m - size - 1) / factorial(m)
                for S in map(frozenset, combinations(others, size)):
                    phi[i, j] += weight * (v[i][S | {j}] - v[i][S])
    return phi


def shapley_by_columns(f, data, treatments, controls):
    """A second reference, fast enough for many rows: every treatment column is a player.

    A treatment that is off adds nothing when it joins. A player that never adds anything gets
    0 and does not change what the others get, so playing all k columns gives the same split
    as playing only the row's active ones.
    """
    k, on = len(treatments), is_on(data, treatments)
    frame = model_frame(data, treatments, controls)
    v = {}
    for size in range(k + 1):
        for S in map(frozenset, combinations(range(k), size)):
            rows = frame.copy()
            for j, t in enumerate(treatments):
                if j not in S:
                    null_off = not is_numeric_dtype(data[t]) or data[t].isna().any()
                    rows[t] = rows[t].where(~on[:, j], np.nan if null_off else 0.0)
            v[S] = np.asarray(f(rows), float)
    phi = np.zeros(on.shape)
    for j in range(k):
        for S in v:
            if j not in S:
                weight = factorial(len(S)) * factorial(k - len(S) - 1) / factorial(k)
                phi[:, j] += weight * (v[S | {j}] - v[S])
    return phi, v[frozenset()]


def interaction_by_subsets(v, on):
    """Shapley interaction index of every pair, summed over rows, and the rows holding both."""
    k = on.shape[1]
    total, rows = np.zeros((k, k)), np.zeros((k, k), int)
    for i in range(len(on)):
        players = np.flatnonzero(on[i]).tolist()
        m = len(players)
        for a, b in combinations(players, 2):
            rows[a, b] += 1
            others = [p for p in players if p not in (a, b)]
            for size in range(m - 1):
                weight = factorial(size) * factorial(m - size - 2) / factorial(m - 1)
                for S in map(frozenset, combinations(others, size)):
                    total[a, b] += weight * (
                        v[i][S | {a, b}] - v[i][S | {a}] - v[i][S | {b}] + v[i][S]
                    )
    return total, rows


def assert_lift_is_true(lift, f, data, treatments, controls, edges=(), observed=None):
    """Values, base values, zeros and efficiency against the walk over orderings."""
    v, on = game_values(f, data, treatments, controls, observed)
    phi = shapley_by_orderings(v, on, closure(edges, treatments))

    assert lift.values.index.equals(data.index) and list(lift.values.columns) == treatments
    assert lift.base_values.index.equals(data.index)
    assert_allclose(lift.values.to_numpy(), phi, atol=1e-9)
    assert_allclose(lift.base_values.to_numpy(), [v[i][frozenset()] for i in range(len(v))])
    assert (lift.values.to_numpy()[~on] == 0).all()  # exactly zero, not nearly zero
    as_observed = f(model_frame(data, treatments, controls, observed))
    assert_allclose(
        lift.base_values.to_numpy() + lift.values.to_numpy().sum(1), as_observed, atol=1e-9
    )


def spy(f, data, treatments, controls):
    """Wrap a model so it checks every frame it is handed and counts calls by combination."""
    calls = Counter()

    def model(frame):
        assert isinstance(frame, pd.DataFrame) and list(frame.columns) == controls + treatments
        for c in frame.columns:
            if is_numeric_dtype(data[c]):
                assert frame[c].dtype == np.float64, c
            elif isinstance(data[c].dtype, pd.CategoricalDtype):
                assert frame[c].dtype == data[c].dtype, c  # levels kept, unused ones included
            else:
                assert isinstance(frame[c].dtype, pd.CategoricalDtype), c
        calls.update(labels(is_on(frame, treatments), treatments))
        return f(frame)

    return model, calls


def assert_support_is_true(lift, calls, observed):
    """The support table lists exactly the model calls made and how often each was observed."""
    treatments = lift.treatments
    seen = Counter(labels(is_on(observed, treatments), treatments))
    support = lift.support
    assert list(support.columns) == ["combination", "rows", "evaluations", "thin"]
    assert support.combination.is_unique
    assert dict(zip(support.combination, support.evaluations, strict=True)) == dict(calls)
    assert support.rows.tolist() == [seen[c] for c in support.combination]
    assert support.thin.tolist() == [seen[c] < 30 for c in support.combination]
    assert support.evaluations.is_monotonic_decreasing

    thin = support.evaluations[support.thin].sum() / support.evaluations.sum()
    assert any(f"{thin:.0%}" in note for note in lift.notes) == (thin > 0.05)


def summary_by_hand(values, on):
    rows = {}
    for j, t in enumerate(values.columns):
        got = values[t][on[:, j]]  # the lift of the rows that received treatment t
        rows[t] = {
            "treated": len(got),
            "share_treated": len(got) / len(values),
            "total_lift": got.sum(),
            "lift_per_treated": got.mean(),
            "p10": got.quantile(0.1),
            "p90": got.quantile(0.9),
        }
    out = pd.DataFrame(rows).T
    out["share_of_lift"] = out.total_lift / out.total_lift.sum()
    return out.sort_values("total_lift", ascending=False)


def assert_summary(got, expected):
    assert list(got.columns) == SUMMARY_COLUMNS and got.index.name == "treatment"
    assert got.total_lift.is_monotonic_decreasing
    assert_frame_equal(got.loc[expected.index], expected, check_dtype=False, check_names=False)


def assert_summary_by(lift, by):
    got = sl.summary(lift, by=by)
    assert list(got.index.names) == [by, "treatment"]
    level, block_of = lift.data[by], got.index.get_level_values(0)
    on = is_on(lift.data, lift.treatments)
    if is_numeric_dtype(level) and level.nunique() > 8:  # quartiles
        cuts = level.quantile([0.25, 0.5, 0.75]).to_numpy()
        quartile = (level.to_numpy()[:, None] > cuts).sum(1)
        blocks = sorted(block_of.unique())
        assert_allclose([b.right for b in blocks], [*cuts, level.max()], atol=1e-3)
        members = {b: (quartile == q) & level.notna().to_numpy() for q, b in enumerate(blocks)}
    else:  # one block per level, rows with a null level left out
        assert set(block_of) == set(level.dropna().unique())
        members = {b: (level == b).to_numpy() for b in block_of.unique()}
    assert len(got) == len(members) * len(lift.treatments)
    for b, rows in members.items():
        block = got[block_of == b].droplevel(0)
        assert_summary(block, summary_by_hand(lift.values[rows], on[rows]))


# ---- the public surface


def test_public_names_and_signatures():
    assert set(sl.__all__) == {
        "Lift",
        "explain",
        "summary",
        "what_if",
        "check",
        "plots",
        "datasets",
    }
    assert str(inspect.signature(sl.explain)) == (
        "(data, target, treatments, controls, model=None, structure=None)"
    )
    assert str(inspect.signature(sl.summary)) == "(lift, by=None)"
    assert str(inspect.signature(sl.what_if)) == "(lift, /, **treatments)"
    assert str(inspect.signature(sl.datasets.make_pizza)) == ("(n=20000, seed=0, randomized=False)")
    assert [field.name for field in dataclasses.fields(sl.Lift)] == [
        "values",
        "base_values",
        "data",
        "observed",
        "target",
        "treatments",
        "controls",
        "model",
        "structure",
        "pairs",
        "support",
        "notes",
    ]


# ---- the reference itself


def test_the_two_references_agree():
    rng = np.random.default_rng(0)
    data = random_frame(rng, 25, KINDS[:5])
    treatments = list(data.columns[3:])
    v, on = game_values(random_model(0, CONTROLS + treatments), data, treatments, CONTROLS)
    assert_allclose(shapley_by_orderings(v, on), shapley_by_subsets(v, on), atol=1e-12)


def test_the_column_reference_agrees_too():
    rng = np.random.default_rng(1)
    data = random_frame(rng, 25, KINDS)
    treatments = list(data.columns[3:])
    f = random_model(1, CONTROLS + treatments)
    v, on = game_values(f, data, treatments, CONTROLS)
    phi, base = shapley_by_columns(f, data, treatments, CONTROLS)
    assert_allclose(phi, shapley_by_subsets(v, on), atol=1e-12)
    assert_allclose(base, [v[i][frozenset()] for i in range(len(v))])


def test_a_game_worked_by_hand():
    # v(nothing) = 10, v(a) = 11, v(b) = 12, v(a and b) = 14.5
    data = pd.DataFrame({"x": [0.0, 0.0, 0.0, 0.0], "a": [1, 1, 0, 0], "b": [1, 0, 1, 0]})
    lift = sl.explain(
        data, None, ["a", "b"], ["x"], model=lambda d: 10 + d.a + 2 * d.b + 1.5 * d.a * d.b
    )
    assert_allclose(lift.values.to_numpy(), [[1.75, 2.75], [1, 0], [0, 2], [0, 0]])
    assert_allclose(lift.base_values, 10)
    assert lift.pairs.rows_with_both.tolist() == [1]
    assert_allclose(lift.pairs.total_synergy, 1.5)  # together 4.5, solo 1 and 2


# ---- random models, 2 to 6 treatments of every type, every kind of index


@pytest.fixture(scope="module", params=range(14))
def case(request):
    seed = request.param
    rng = np.random.default_rng(seed)
    kinds = [KINDS[(3 * seed + j) % len(KINDS)] for j in range(2 + seed % 5)]
    data = random_frame(rng, 40, kinds)
    data.index = random_index(INDEXES[seed % len(INDEXES)], len(data), rng)
    treatments = list(data.columns[3:])
    f = random_model(seed, CONTROLS + treatments)
    model, calls = spy(f, data, treatments, CONTROLS)
    untouched = data.copy()
    lift = sl.explain(data, None, treatments, CONTROLS, model=model)
    assert_frame_equal(data, untouched)  # explain leaves the data alone
    return SimpleNamespace(
        data=data, treatments=treatments, f=f, model=model, calls=calls, lift=lift
    )


def test_values_match_a_walk_over_every_ordering(case):
    assert_lift_is_true(case.lift, case.f, case.data, case.treatments, CONTROLS)
    assert case.lift.data is case.data and case.lift.model is case.model
    assert case.lift.target is None and case.lift.structure == []
    assert case.lift.treatments == case.treatments and case.lift.controls == CONTROLS


def test_support_lists_exactly_the_model_calls(case):
    assert_support_is_true(case.lift, case.calls, case.data)
    m = is_on(case.data, case.treatments).sum(1)
    assert sum(case.calls.values()) == (2**m).sum()  # every coalition once, nothing else


def test_pairs_match_the_interaction_index(case):
    v, on = game_values(case.f, case.data, case.treatments, CONTROLS)
    total, rows = interaction_by_subsets(v, on)
    pairs = case.lift.pairs
    assert list(pairs.columns) == [
        "treatment_a",
        "treatment_b",
        "rows_with_both",
        "synergy_per_row",
        "total_synergy",
    ]
    assert len(pairs) == (rows > 0).sum()  # only pairs that co-occur
    for pair in pairs.itertuples():
        a, b = sorted(case.treatments.index(t) for t in (pair.treatment_a, pair.treatment_b))
        assert pair.rows_with_both == rows[a, b]
        assert_allclose(pair.total_synergy, total[a, b], atol=1e-9)
        assert_allclose(pair.synergy_per_row, total[a, b] / rows[a, b], atol=1e-9)


def test_summary_recomputed_by_hand(case):
    on = is_on(case.data, case.treatments)
    assert_summary(sl.summary(case.lift), summary_by_hand(case.lift.values, on))
    for by in ["region", "visits", "age", *case.treatments]:
        assert_summary_by(case.lift, by)


def test_report(case):
    report = repr(case.lift)
    assert str(case.lift) == report and report.isascii()
    assert "conditional lift" in report.lower()
    for word in ["confounding", "plausible", "before treatment", "interference"]:
        assert word in report  # the assumptions
    assert all(t in report for t in case.treatments)
    assert all(note in report for note in case.lift.notes)
    if len(case.lift.pairs):
        strongest = case.lift.pairs.loc[case.lift.pairs.total_synergy.abs().idxmax()]
        line = next(line for line in report.splitlines() if "synergy" in line.lower())
        assert strongest.treatment_a in line and strongest.treatment_b in line


ON_VALUE = {
    "bool": True,
    "binary": 1,
    "amount_nan": 5.0,
    "amount_zero": 5,
    "amount_mixed": 5.0,
    "text": "a",
    "categorical": "a",
}


def test_what_if_everyone_gets_a_treatment(case):
    for t in case.treatments:
        value = ON_VALUE[t.split("_", 1)[1]]
        edited = case.data.assign(**{t: value})
        case.calls.clear()
        scenario = sl.what_if(case.lift, **{t: value})
        # Off values and category levels are those of the data the model learned from.
        assert_lift_is_true(scenario, case.f, edited, case.treatments, CONTROLS, observed=case.data)
        assert_support_is_true(scenario, case.calls, case.data)  # counted on the observed rows
        assert_frame_equal(scenario.data, edited, check_dtype=False)
        assert scenario.model is case.model and scenario.controls == CONTROLS
        # Nothing about "all treatments off" changed, so the base values cannot move.
        assert_allclose(scenario.base_values, case.lift.base_values)
        assert not scenario.values[t].eq(0).all()
        repr(scenario), sl.summary(scenario, by="region")


def test_what_if_nobody_gets_a_treatment(case):
    for j, t in enumerate(case.treatments):
        # The column's own off value: null where it has nulls or is text, else 0.
        null_off = not is_numeric_dtype(case.data[t]) or case.data[t].isna().any()
        off = None if null_off else 0
        scenario = sl.what_if(case.lift, **{t: off})
        assert (scenario.values[t] == 0).all()
        assert_allclose(scenario.base_values, case.lift.base_values, err_msg=t)
        # The same game as switching the column off by hand in the data.
        expected = sl.explain(
            case.data.assign(**{t: off}), None, case.treatments, CONTROLS, model=case.f
        )
        others = [c for i, c in enumerate(case.treatments) if i != j]
        assert_allclose(scenario.values[others], expected.values[others], atol=1e-9)


def test_what_if_off_means_the_off_value_of_the_column():
    # None and 0 both mean off, and the model must get the column's own off value either way.
    #   push has no nulls, so its off value is 0, also for what_if(lift, push=None).
    #   coupon is off when null, also for what_if(lift, coupon=0).
    # base_values, the "all treatments off" prediction, must not move.
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "push": [1, 0, 1], "coupon": [5.0, np.nan, np.nan]})

    def model(d):  # a null push is not a 0 push, a null coupon is not a $0 coupon
        return d.x + 2 * d.push.fillna(10) + d.coupon.fillna(-100)

    lift = sl.explain(data, None, ["push", "coupon"], ["x"], model=model)
    assert_allclose(lift.base_values, [-99, -98, -97])
    for scenario in [{"push": None}, {"coupon": 0}, {"coupon": None}, {"push": 0}]:
        nobody = sl.what_if(lift, **scenario)
        assert (nobody.values[list(scenario)] == 0).all(axis=None)
        assert_allclose(nobody.base_values, [-99, -98, -97], err_msg=str(scenario))


def test_what_if_matches_explain_on_an_edited_frame(case):
    # Several treatments at once. The edit keeps a null wherever the column had one, so both
    # calls read the same off value.
    changes = {t: ON_VALUE[t.split("_", 1)[1]] for t in case.treatments[:2]}
    edited = case.data.copy()
    for t, value in changes.items():
        edited[t] = edited[t].where(~(edited.visits > 2), value)
    edited = edited.astype(case.data.dtypes)
    whole = {t: edited[t] for t in changes}
    scenario = sl.what_if(case.lift, **whole)
    expected = sl.explain(edited, None, case.treatments, CONTROLS, model=case.f)
    assert_allclose(scenario.values, expected.values, atol=1e-9)
    assert_allclose(scenario.base_values, expected.base_values)
    assert scenario.pairs.equals(expected.pairs)


# ---- many rows


def test_many_rows_in_several_batches_with_roles_in_any_order():
    rng = np.random.default_rng(2)
    data = random_frame(rng, 6000, KINDS, share_on=0.8)
    data.index = random_index("labels", len(data), rng)
    treatments = rng.permutation(data.columns[3:]).tolist()  # not the order of the data
    controls = CONTROLS[::-1]
    f = random_model(2, controls + treatments)
    batches = []

    def model(frame):
        assert list(frame.columns) == controls + treatments
        batches.append(len(frame))
        return f(frame)

    lift = sl.explain(data, None, treatments, controls, model=model)
    m = is_on(data, treatments).sum(1)
    assert sum(batches) == (2**m).sum() and max(batches) <= 2**17
    assert len(batches) > len(np.unique(m))  # some group of rows was split across batches

    phi, base = shapley_by_columns(f, data, treatments, controls)
    assert_allclose(lift.values.to_numpy(), phi, atol=1e-9)
    assert_allclose(lift.base_values, base)
    assert lift.values.index.equals(data.index) and list(lift.values.columns) == treatments
    on = is_on(data, treatments)
    assert_summary(sl.summary(lift), summary_by_hand(lift.values, on))
    assert lift.support.rows.sum() == len(data)  # every observed combination was evaluated
    assert not lift.support.thin.all() and lift.support.evaluations.sum() == sum(batches)


def test_more_than_64_treatments():
    # Treatment combinations must not be packed into one 64-bit integer: the 65th treatment
    # column and later ones would be switched off in every model call.
    k = 70
    rng = np.random.default_rng(0)
    on = np.zeros((50, k), int)
    for row in on:
        row[rng.choice(k, 3, replace=False)] = 1  # three treatments per row
    treatments = [f"t{j}" for j in range(k)]
    data = pd.DataFrame(on, columns=treatments).assign(x=1.0)
    worth = np.arange(1, k + 1.0)  # treatment j adds j + 1

    lift = sl.explain(data, None, treatments, ["x"], model=lambda d: d[treatments] @ worth)
    assert_allclose(lift.values.to_numpy(), on * worth, atol=1e-9)
    assert lift.support.rows.sum() == 50


# ---- edge frames


@pytest.mark.parametrize("index", INDEXES)
def test_a_single_row(index):
    rng = np.random.default_rng(3)
    data = random_frame(rng, 1, KINDS, share_on=1)
    data.index = random_index(index, 1, rng)
    treatments = list(data.columns[3:])
    f = random_model(3, CONTROLS + treatments)
    model, calls = spy(f, data, treatments, CONTROLS)
    lift = sl.explain(data, None, treatments, CONTROLS, model=model)
    assert_lift_is_true(lift, f, data, treatments, CONTROLS)
    assert_support_is_true(lift, calls, data)
    assert sum(calls.values()) == 2**7 and len(lift.pairs) == 21
    assert_summary(sl.summary(lift), summary_by_hand(lift.values, is_on(data, treatments)))
    repr(lift)


def test_nobody_is_treated():
    data = random_frame(np.random.default_rng(4), 50, KINDS, share_on=0)
    treatments = list(data.columns[3:])
    f = random_model(4, CONTROLS + treatments)
    model, calls = spy(f, data, treatments, CONTROLS)
    lift = sl.explain(data, None, treatments, CONTROLS, model=model)
    assert (lift.values == 0).all(axis=None) and lift.values.shape == (50, 7)
    assert_allclose(lift.base_values, f(model_frame(data, treatments, CONTROLS)))
    assert calls == {"none": 50} and len(lift.pairs) == 0
    assert lift.support.to_dict("records") == [
        {"combination": "none", "rows": 50, "evaluations": 50, "thin": False}
    ]
    summary = sl.summary(lift)
    assert (summary.treated == 0).all() and (summary.total_lift == 0).all()
    assert summary.lift_per_treated.isna().all()
    assert "conditional lift" in repr(lift).lower()
    assert (sl.what_if(lift, **{treatments[0]: None}).values == 0).all(axis=None)


def test_everyone_is_treated():
    data = random_frame(np.random.default_rng(5), 35, KINDS[:5], share_on=1)
    treatments = list(data.columns[3:])
    f = random_model(5, CONTROLS + treatments)
    model, calls = spy(f, data, treatments, CONTROLS)
    lift = sl.explain(data, None, treatments, CONTROLS, model=model)
    assert_lift_is_true(lift, f, data, treatments, CONTROLS)
    assert_support_is_true(lift, calls, data)
    assert len(lift.support) == 2**5 and lift.support.rows.sum() == 35  # only "all on" was seen
    assert (lift.pairs.rows_with_both == 35).all() and len(lift.pairs) == 10
    assert (sl.summary(lift).share_treated == 1).all()
    for t in treatments:  # one note per treatment that is never off
        assert sum(t in note for note in lift.notes) == 1


def test_no_thin_note_when_every_combination_is_well_observed():
    data = random_frame(np.random.default_rng(6), 2000, ["binary", "amount_nan"], share_on=0.5)
    treatments = list(data.columns[3:])
    model, calls = spy(random_model(6, CONTROLS + treatments), data, treatments, CONTROLS)
    lift = sl.explain(data, None, treatments, CONTROLS, model=model)
    assert_support_is_true(lift, calls, data)
    assert not lift.support.thin.any() and lift.notes == []


def test_one_treatment_and_no_controls():
    data = pd.DataFrame({"dose": [0.0, 1.0, 4.0, np.nan]}, index=list("wxyz"))
    lift = sl.explain(data, None, ["dose"], [], model=lambda d: 3 + d.dose.fillna(-1))
    assert_allclose(lift.values.dose, [0, 2, 5, 0])  # off is null here, worth 3 - 1 = 2
    assert_allclose(lift.base_values, [2, 2, 2, 2])  # an observed 0 is scored as null too
    assert len(lift.pairs) == 0


def test_the_off_value_is_null_only_when_the_column_has_nulls():
    def model(d):  # a null dose is worth -7, a zero dose 0
        return d.x + d.dose.fillna(-7)

    with_nulls = pd.DataFrame({"x": [1.0, 2.0, 3.0], "dose": [5.0, np.nan, 2.0]})
    lift = sl.explain(with_nulls, None, ["dose"], ["x"], model=model)
    assert_allclose(lift.values.dose, [12, 0, 9])

    without_nulls = pd.DataFrame({"x": [1.0, 2.0, 3.0], "dose": [5.0, 0.0, 2.0]})
    lift = sl.explain(without_nulls, None, ["dose"], ["x"], model=model)
    assert_allclose(lift.values.dose, [5, 0, 2])


@pytest.mark.parametrize("dtype", ["boolean", "Int64", "Float64"])
def test_nullable_pandas_dtypes(dtype):
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    data["t"] = pd.array([1, 0, None, 1], dtype=dtype)
    lift = sl.explain(data, None, ["t"], ["x"], model=lambda d: d.x * d.t.fillna(-1))
    assert_allclose(lift.values.t, [2, 0, 0, 8])  # off is null: x - (-x)
    assert_allclose(lift.base_values, [-1, -2, -3, -4])  # the 0 is scored as null
    assert sl.summary(lift).treated.t == 2


def test_true_false_column_with_missing_values():
    # pandas stores True / False / None as object dtype. It is still a flag, not a campaign
    # name with the levels False and True: rows with False are not treated.
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "sent": [True, False, None, True]})
    assert data.sent.dtype == object
    lift = sl.explain(data, None, ["sent"], ["x"], model=lambda d: d.x)
    assert sl.summary(lift).treated.sent == 2
    assert dict(zip(lift.support.combination, lift.support.rows, strict=True)) == {
        "none": 2,
        "sent": 2,
    }


# ---- what counts as a model


def test_predict_proba_then_predict_then_call():
    data = random_frame(np.random.default_rng(7), 30, ["binary", "amount_nan", "text"])
    treatments = list(data.columns[3:])
    f = random_model(7, CONTROLS + treatments)

    def p(frame):
        return 1 / (1 + np.exp(-f(frame)))

    class Classifier:
        def predict_proba(self, frame):
            return np.column_stack([1 - p(frame), p(frame)])

        def predict(self, frame):
            return p(frame) > 0.5

    class Regressor:
        def predict(self, frame):
            return f(frame)

        def __call__(self, frame):
            raise AssertionError("predict comes before a plain call")

    for model, truth in [(Classifier(), p), (Regressor(), f), (f, f)]:
        lift = sl.explain(data, None, treatments, CONTROLS, model=model)
        assert lift.model is model
        assert_lift_is_true(lift, truth, data, treatments, CONTROLS)


# ---- the default model


@pytest.fixture(scope="module")
def survey():
    rng = np.random.default_rng(8)
    data = random_frame(rng, 1500, ["binary", "amount_nan", "text", "bool"])
    treatments = list(data.columns[3:])
    signal = random_model(8, CONTROLS + treatments)(model_frame(data, treatments, CONTROLS))
    data["y"] = signal + rng.normal(0, 0.3, len(data))
    data["won"] = (data.y > data.y.median()).astype(int)
    return data, treatments


def test_default_regressor_is_plain_sklearn_and_values_are_true(survey):
    data, treatments = survey
    lift = sl.explain(data, "y", treatments, CONTROLS)
    assert type(lift.model) is HistGradientBoostingRegressor and lift.target == "y"

    frame = model_frame(data, treatments, CONTROLS)
    mine = HistGradientBoostingRegressor(random_state=0).fit(frame, data.y)
    assert_allclose(lift.model.predict(frame), mine.predict(frame))
    assert_lift_is_true(lift, lift.model.predict, data, treatments, CONTROLS)
    assert_summary(sl.summary(lift), summary_by_hand(lift.values, is_on(data, treatments)))
    assert_summary_by(lift, "won")  # a column that plays no role


@pytest.mark.parametrize("coding", ["int", "bool", "text", "whole dollars"])
def test_two_valued_target_is_explained_as_a_probability(survey, coding):
    data, treatments = survey
    data = data.head(700).copy()
    data["target"] = {
        "int": data.won,
        "bool": data.won == 1,
        "text": np.where(data.won == 1, "yes", "no"),
        "whole dollars": data.won * 50.0,
    }[coding]
    lift = sl.explain(data, "target", treatments, CONTROLS)
    assert type(lift.model) is HistGradientBoostingClassifier

    def probability(frame):
        return lift.model.predict_proba(frame)[:, 1]

    frame = model_frame(data, treatments, CONTROLS)
    mine = HistGradientBoostingClassifier(random_state=0).fit(frame, data.won)
    assert_allclose(probability(frame), mine.predict_proba(frame)[:, 1])
    assert_lift_is_true(lift, probability, data, treatments, CONTROLS)
    assert lift.base_values.between(0, 1).all()
    assert (lift.base_values + lift.values.sum(axis=1)).between(0, 1).all()
    assert "probability" in repr(lift)


def test_two_valued_target_in_dollars_and_cents(survey):
    # Two unique values select the classifier, and sklearn classifiers refuse a float target
    # that is not whole numbers. Revenue of 0 or 49.99 is such a target.
    data, treatments = survey
    data = data.head(700).assign(revenue=lambda d: d.won * 49.99)
    lift = sl.explain(data, "revenue", treatments, CONTROLS)
    as_observed = lift.base_values + lift.values.sum(axis=1)
    if type(lift.model) is HistGradientBoostingClassifier:
        assert as_observed.between(0, 1).all()  # the probability of the higher value
    else:
        assert as_observed.between(-5, 55).all()  # dollars


def test_three_valued_target_gets_a_regressor(survey):
    data, treatments = survey
    data = data.head(300).assign(stars=lambda d: pd.qcut(d.y, 3, labels=False))
    lift = sl.explain(data, "stars", treatments, CONTROLS)
    assert type(lift.model) is HistGradientBoostingRegressor


def test_fitted_model_explains_new_rows(survey):
    data, treatments = survey
    lift = sl.explain(data, "y", treatments, CONTROLS)
    new = random_frame(np.random.default_rng(9), 200, ["binary", "amount_nan", "text", "bool"])
    again = sl.explain(new, None, treatments, CONTROLS, model=lift.model)
    assert again.model is lift.model
    assert_lift_is_true(again, lift.model.predict, new, treatments, CONTROLS)

    # A slice of the training rows gets the numbers it got the first time.
    # So does a slice that holds only one level of the text treatment.
    for part in [data.iloc[100:400], data[data[treatments[2]] == "a"]]:
        assert part[treatments[1]].isna().any()  # the amount keeps its null off value
        again = sl.explain(part, "y", treatments, CONTROLS, model=lift.model)
        assert_allclose(again.values, lift.values.loc[part.index], atol=1e-9)
        assert_allclose(again.base_values, lift.base_values.loc[part.index])


def test_fitted_model_explains_the_treated_rows_alone(survey):
    # Among rows that all hold an amount the column has no null left. The default model
    # remembers that off is null there, so the same row and the same model give the same lift.
    data, treatments = survey
    lift = sl.explain(data, "y", treatments, CONTROLS)
    amount = treatments[1]
    treated = data[data[amount].notna()]
    again = sl.explain(treated, None, treatments, CONTROLS, model=lift.model)
    assert_allclose(again.values, lift.values.loc[treated.index], atol=1e-9)
    assert_allclose(again.base_values, lift.base_values.loc[treated.index])


# ---- structure: ordered credit and mediators


def test_ordered_credit_example_from_the_design():
    # v = (v0, v_A, v_B, v_AB) = (0, 1, 2, 4.5)
    data = pd.DataFrame({"x": [0.0, 0.0, 0.0], "A": [1, 1, 0], "B": [1, 0, 1]})

    def model(d):
        return d.A + 2 * d.B + 1.5 * d.A * d.B

    lift = sl.explain(data, None, ["A", "B"], ["x"], model=model, structure=[("A", "B")])
    assert_allclose(lift.values.to_numpy(), [[1.0, 3.5], [1, 0], [0, 2]])
    assert lift.structure == [("A", "B")]
    lift = sl.explain(data, None, ["A", "B"], ["x"], model=model, structure=[("B", "A")])
    assert_allclose(lift.values.to_numpy(), [[2.5, 2.0], [1, 0], [0, 2]])


def test_a_chain_orders_its_ends_even_when_the_middle_is_off():
    data = pd.DataFrame({"x": [1.0], "A": [1], "B": [0], "C": [1]})

    def model(d):
        return d.x + d.A + 2 * d.C + 4 * d.A * d.C

    lift = sl.explain(
        data, None, ["A", "B", "C"], ["x"], model=model, structure=[("A", "B"), ("B", "C")]
    )
    assert_allclose(lift.values.to_numpy(), [[1, 0, 6]])  # A first, then C


@pytest.mark.parametrize("seed", range(10))
def test_ordered_credit_matches_the_allowed_orderings(seed):
    rng = np.random.default_rng(20 + seed)
    k = 3 + seed % 4
    data = random_frame(rng, 30, [KINDS[(seed + j) % len(KINDS)] for j in range(k)], 0.75)
    data.index = random_index(INDEXES[seed % len(INDEXES)], len(data), rng)
    treatments = list(data.columns[3:])
    order = rng.permutation(k)  # a random DAG: edges only run forward along this order
    edges = [
        (treatments[a], treatments[b])
        for a, b in combinations(order.tolist(), 2)
        if rng.random() < 0.4
    ] or [(treatments[order[0]], treatments[order[-1]])]
    f = random_model(seed, CONTROLS + treatments)
    model, calls = spy(f, data, treatments, CONTROLS)

    lift = sl.explain(data, None, treatments, CONTROLS, model=model, structure=edges)
    assert lift.structure == edges
    assert_lift_is_true(lift, f, data, treatments, CONTROLS, edges)
    assert_support_is_true(lift, calls, data)

    plain = sl.explain(data, None, treatments, CONTROLS, model=f)
    assert not np.allclose(lift.values, plain.values)  # the ordering did something
    assert_allclose(lift.values.sum(axis=1), plain.values.sum(axis=1), atol=1e-9)
    assert_allclose(lift.base_values, plain.base_values)


@pytest.fixture(scope="module")
def with_mediator():
    rng = np.random.default_rng(10)
    data = random_frame(rng, 300, ["binary", "amount_nan", "text"])
    treatments = list(data.columns[3:])
    data["clicks"] = rng.poisson(2 + 3 * data[treatments[0]])  # raised by the first treatment
    data["visits_after"] = data.clicks + rng.poisson(1, len(data))
    data["y"] = data.clicks + rng.normal(size=len(data)) + data.visits
    return data, treatments


@pytest.mark.parametrize(
    "extra",
    [
        [("t0_binary", "clicks")],
        [("t0_binary", "somewhere"), ("somewhere", "clicks")],  # through an unlisted column
        [("y", "clicks")],  # after the target
        [("t1_amount_nan", "clicks"), ("region", "age")],
    ],
)
def test_a_mediator_leaves_the_model(with_mediator, extra):
    data, treatments = with_mediator
    lift = sl.explain(data, "y", treatments, [*CONTROLS, "clicks"], structure=extra)
    assert lift.controls == CONTROLS and lift.structure == extra
    assert sum("clicks" in note for note in lift.notes) == 1
    assert list(lift.model.feature_names_in_) == CONTROLS + treatments

    without = sl.explain(data, "y", treatments, CONTROLS)
    assert_frame_equal(lift.values, without.values)
    assert not any("clicks" in note for note in without.notes)


def test_two_mediators_in_a_chain_both_leave(with_mediator):
    data, treatments = with_mediator
    lift = sl.explain(
        data,
        "y",
        treatments,
        [*CONTROLS, "clicks", "visits_after"],
        structure=[(treatments[0], "clicks"), ("clicks", "visits_after")],
    )
    assert lift.controls == CONTROLS


def test_structure_errors(with_mediator):
    data, treatments = with_mediator
    controls = [*CONTROLS, "clicks"]
    f = random_model(0, controls + treatments)
    with pytest.raises(ValueError):  # the user's model already uses the mediator
        sl.explain(data, "y", treatments, controls, model=f, structure=[(treatments[0], "clicks")])
    with pytest.raises(ValueError):  # treatment-confounder feedback
        sl.explain(
            data,
            "y",
            treatments,
            controls,
            structure=[(treatments[0], "clicks"), ("clicks", treatments[1])],
        )


def test_edges_between_controls_change_nothing(with_mediator):
    data, treatments = with_mediator
    f = random_model(1, CONTROLS + treatments)
    extra = [("age", "visits"), ("region", treatments[0]), (treatments[1], "y"), ("age", "y")]
    lift = sl.explain(data, "y", treatments, CONTROLS, model=f, structure=extra)
    plain = sl.explain(data, "y", treatments, CONTROLS, model=f)
    assert lift.structure == extra and lift.controls == CONTROLS and lift.notes == plain.notes
    assert_frame_equal(lift.values, plain.values)
    assert_frame_equal(lift.pairs, plain.pairs)


# ---- interactions


def test_synergy_of_two_treatments_is_together_minus_solo():
    rng = np.random.default_rng(11)
    data = random_frame(rng, 200, ["amount_nan", "text"], share_on=0.6)
    a, b = treatments = list(data.columns[3:])
    f = random_model(11, CONTROLS + treatments)
    lift = sl.explain(data, None, treatments, CONTROLS, model=f)

    both = data[data[a].notna() & data[b].notna()]
    frame = model_frame(both, treatments, CONTROLS, data)
    together = f(frame) - f(frame.assign(**{a: np.nan, b: np.nan}))
    solo_a = f(frame.assign(**{b: np.nan})) - f(frame.assign(**{a: np.nan, b: np.nan}))
    solo_b = f(frame.assign(**{a: np.nan})) - f(frame.assign(**{a: np.nan, b: np.nan}))
    synergy = together - solo_a - solo_b

    (pair,) = lift.pairs.itertuples()
    assert {pair.treatment_a, pair.treatment_b} == {a, b} and pair.rows_with_both == len(both)
    assert_allclose(pair.total_synergy, synergy.sum())
    assert_allclose(pair.synergy_per_row, synergy.mean())
    # With two players each one gets its solo lift plus half the synergy.
    assert_allclose(lift.values.loc[both.index, a], solo_a + synergy / 2, atol=1e-9)


def test_an_additive_model_has_no_synergy():
    data = random_frame(np.random.default_rng(12), 60, KINDS[:6], share_on=0.7)
    treatments = list(data.columns[3:])

    def model(d):  # each treatment adds its own amount, scaled by a control
        return d.visits + sum((j + 1) * d.visits * d[t].notna() for j, t in enumerate(treatments))

    lift = sl.explain(data, None, treatments, CONTROLS, model=model)
    assert_allclose(lift.pairs.total_synergy, 0, atol=1e-9)
    solo = model(data[CONTROLS + treatments]) - model(data.assign(**{treatments[2]: np.nan}))
    assert_allclose(lift.values[treatments[2]], solo, atol=1e-9)


# ---- more than 8 active treatments: sampled orderings


@pytest.fixture(scope="module")
def wide():
    rng = np.random.default_rng(13)
    data = random_frame(rng, 40, ["bool", "binary", "amount_nan", "amount_zero", "text"] * 2, 0.93)
    treatments = list(data.columns[3:])
    m = is_on(data, treatments).sum(1)
    assert (m > 8).sum() > 20 and (m <= 8).sum() >= 3  # both paths are exercised
    return data, treatments, m


def test_sampled_rows_are_exact_for_a_pairwise_model(wide):
    # A walk and its reverse average out every pairwise interaction, so antithetic pairs
    # are exact when the model has nothing beyond pairs.
    data, treatments, m = wide
    f = random_model(13, CONTROLS + treatments, pairwise_only=True)
    model, calls = spy(f, data, treatments, CONTROLS)
    lift = sl.explain(data, None, treatments, CONTROLS, model=model)

    v, on = game_values(f, data, treatments, CONTROLS)
    assert_allclose(lift.values.to_numpy(), shapley_by_subsets(v, on), atol=1e-9)
    assert_allclose(lift.base_values, [v[i][frozenset()] for i in range(len(v))])
    assert (lift.values.to_numpy()[~on] == 0).all()

    # 10 pairs of orderings per sampled row: nothing, everything, and m - 1 steps each way.
    budget = np.where(m > 8, 2 + 2 * 10 * (m - 1), 2**m)
    assert sum(calls.values()) == budget.sum()
    assert_support_is_true(lift, calls, data)
    assert sum(f"{(m > 8).sum()} rows" in note for note in lift.notes) == 1

    # Pairs come from the exactly computed rows only.
    total, rows = interaction_by_subsets(v, on & (m <= 8)[:, None])
    for pair in lift.pairs.itertuples():
        a, b = treatments.index(pair.treatment_a), treatments.index(pair.treatment_b)
        assert pair.rows_with_both == rows[a, b]
        assert_allclose(pair.total_synergy, total[a, b], atol=1e-9)


def test_sampled_rows_add_up_and_exact_rows_stay_exact(wide):
    data, treatments, m = wide
    f = random_model(14, CONTROLS + treatments)
    lift = sl.explain(data, None, treatments, CONTROLS, model=f)
    v, on = game_values(f, data, treatments, CONTROLS)
    exact = shapley_by_subsets(v, on)

    as_observed = f(model_frame(data, treatments, CONTROLS))
    assert_allclose(lift.base_values + lift.values.sum(axis=1), as_observed, atol=1e-9)
    assert (lift.values.to_numpy()[~on] == 0).all()
    assert_allclose(lift.values.to_numpy()[m <= 8], exact[m <= 8], atol=1e-9)
    error = lift.values.to_numpy()[m > 8] - exact[m > 8]
    assert 1e-6 < np.abs(error).max() and np.sqrt((error**2).mean()) < 0.2 * exact[m > 8].std()

    again = sl.explain(data, None, treatments, CONTROLS, model=f)  # fixed seed
    assert_frame_equal(lift.values, again.values)


def test_sampled_values_are_unbiased():
    # 3,000 copies of one row with 9 active treatments are 3,000 independent estimates.
    rng = np.random.default_rng(15)
    row = random_frame(rng, 1, ["binary", "amount_zero", "amount_nan"] * 3, share_on=1)
    treatments = list(row.columns[3:])
    f = random_model(15, CONTROLS + treatments)
    v, on = game_values(f, row, treatments, CONTROLS)
    exact = shapley_by_subsets(v, on)[0]

    copies = row.loc[row.index.repeat(3000)].reset_index(drop=True)
    lift = sl.explain(copies, None, treatments, CONTROLS, model=f)
    spread = lift.values.std().to_numpy()
    assert spread.min() > 1e-3  # these really are samples
    assert (np.abs(lift.values.mean().to_numpy() - exact) < 5 * spread / np.sqrt(3000)).all()
    assert_allclose(lift.values.sum(axis=1), exact.sum(), atol=1e-9)
    # 10 pairs of orderings should beat 20 independent orderings by a wide margin here, and
    # they must at least reach the precision of 20 marginal contributions per player.
    marginals = np.array(
        [
            [v[0][S | {j}] - v[0][S] for S in v[0] if j not in S]
            for j in np.flatnonzero(on[0]).tolist()
        ]
    )
    assert (spread < 1.5 * marginals.std(1) / np.sqrt(20) + 1e-9).all()


def test_ordered_rows_with_many_treatments_are_exact():
    rng = np.random.default_rng(16)
    data = random_frame(rng, 6, ["binary", "amount_nan", "bool"] * 3, share_on=1)
    treatments = list(data.columns[3:])
    edges = [(treatments[0], treatments[4]), (treatments[4], treatments[8])]
    f = random_model(16, CONTROLS + treatments)
    lift = sl.explain(data, None, treatments, CONTROLS, model=f, structure=edges)

    # 9! orderings are too many to walk for every row, so walk them once for the first row.
    v, on = game_values(f, data.head(1), treatments, CONTROLS, observed=data)
    assert_allclose(
        lift.values.to_numpy()[0],
        shapley_by_orderings(v, on, closure(edges, treatments))[0],
        atol=1e-9,
    )
    assert not any("sampled" in note for note in lift.notes)


# ---- the pizza data and its truth columns

PIZZA_CONTROLS = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
PIZZA_TREATMENTS = ["push", "coupon", "campaign"]
PIZZA_OFF = {"push": 0, "coupon": np.nan, "campaign": None}
PIZZA_TRUTH = [
    ("true_", datasets._pizza_spend),
    ("true_p_", datasets._pizza_order_probability),
]


@pytest.fixture(scope="module", params=[False, True], ids=["targeted", "randomized"])
def pizza(request):
    return sl.datasets.make_pizza(randomized=request.param)


@pytest.fixture(scope="module")
def experiment():
    return sl.datasets.make_pizza(100_000, seed=1, randomized=True)


def pizza_shapley(pizza, value, before=()):
    """Walk every allowed ordering of each row's active treatments with the noiseless function.

    Rows that received the same treatments play the same game, so they are walked together.
    """
    on = is_on(pizza, PIZZA_TREATMENTS)
    credit = pd.DataFrame(0.0, pizza.index, PIZZA_TREATMENTS)
    for pattern in np.unique(on, axis=0):
        rows = pizza[(on == pattern).all(1)]
        players = np.array(PIZZA_TREATMENTS)[pattern].tolist()

        def v(S, rows=rows, players=players):
            return value(rows.assign(**{t: PIZZA_OFF[t] for t in players if t not in S}))

        orders = [
            order
            for order in permutations(players)
            if all(order.index(a) < order.index(b) for a, b in before if a in order and b in order)
        ]
        for order in orders:
            for step, t in enumerate(order):
                credit.loc[rows.index, t] += (v(order[: step + 1]) - v(order[:step])) / len(orders)
    return credit


def pizza_synergy(pizza, value, a, b):
    """Shapley interaction index of treatments a and b, summed over the rows that got both."""
    (c,) = set(PIZZA_TREATMENTS) - {a, b}
    rows = pizza[is_on(pizza, [a, b]).all(1)]

    def v(*S):
        return value(rows.assign(**{t: PIZZA_OFF[t] for t in PIZZA_OFF if t not in S}))

    alone = v(a, b) - v(a) - v(b) + v()  # with the third treatment off
    beside = v(a, b, c) - v(a, c) - v(b, c) + v(c)  # with the third treatment as observed
    third_on = is_on(rows, [c])[:, 0]
    return len(rows), np.where(third_on, (alone + beside) / 2, alone).sum()


def test_pizza_columns(pizza):
    assert len(pizza) == 20_000 and len(sl.datasets.make_pizza(123)) == 123
    assert not sl.datasets.make_pizza(500, seed=1).equals(sl.datasets.make_pizza(500, seed=2))
    assert_frame_equal(sl.datasets.make_pizza(500, seed=1), sl.datasets.make_pizza(500, seed=1))

    truth = [c for c in pizza.columns if c.startswith("true_")]
    assert sorted(truth) == sorted(
        f"{prefix}{name}"
        for prefix in ["true_", "true_p_"]
        for name in ["baseline", "lift", "lift_push", "lift_coupon", "lift_campaign"]
    )
    assert sorted(set(pizza.columns) - set(truth)) == sorted(
        [*PIZZA_CONTROLS, *PIZZA_TREATMENTS, "app_opens_30d", "spend_30d", "ordered_30d"]
    )
    assert set(pizza.push.unique()) == {0, 1}
    assert set(pizza.coupon.dropna().unique()) == {2, 5, 10} and pizza.coupon.isna().any()
    assert set(pizza.campaign.dropna().unique()) == {"meat_feast", "veggie_garden", "family_night"}
    assert pizza.campaign.isna().any() and not is_numeric_dtype(pizza.campaign)
    assert set(pizza.favorite.unique()) == {"pepperoni", "veggie", "meat", "hawaiian"}
    assert set(pizza.ordered_30d.unique()) == {0, 1}
    assert pizza[PIZZA_CONTROLS].notna().all(axis=None)
    assert 0.2 < is_on(pizza, PIZZA_TREATMENTS).mean() < 0.8  # every treatment is common


@pytest.mark.parametrize("prefix, value", PIZZA_TRUTH, ids=["spend", "probability"])
def test_pizza_truth_is_the_shapley_split_of_the_noiseless_function(pizza, prefix, value):
    nothing = value(pizza.assign(**PIZZA_OFF))
    credit = pizza_shapley(pizza, value)
    assert_allclose(pizza[prefix + "baseline"], nothing)
    assert_allclose(pizza[prefix + "lift"], value(pizza) - nothing, atol=1e-12)
    on = is_on(pizza, PIZZA_TREATMENTS)
    for j, t in enumerate(PIZZA_TREATMENTS):
        assert_allclose(pizza[f"{prefix}lift_{t}"], credit[t], atol=1e-12)
        assert (pizza[f"{prefix}lift_{t}"][~on[:, j]] == 0).all()
        assert (pizza[f"{prefix}lift_{t}"][on[:, j]] != 0).mean() > 0.9
    parts = pizza[[f"{prefix}lift_{t}" for t in PIZZA_TREATMENTS]].sum(axis=1)
    assert_allclose(parts, pizza[prefix + "lift"], atol=1e-12)  # efficient

    # The truth is a function of controls and treatments only: app-open luck plays no part.
    shuffled = pizza.assign(app_opens_30d=pizza.app_opens_30d.sample(frac=1, random_state=0).values)
    assert_allclose(value(shuffled), value(pizza))


def test_pizza_probability_truth_is_a_probability(pizza):
    assert pizza.true_p_baseline.between(0, 1).all()
    assert (pizza.true_p_baseline + pizza.true_p_lift).between(0, 1).all()


@pytest.mark.parametrize("prefix, value", PIZZA_TRUTH, ids=["spend", "probability"])
def test_explain_with_the_noiseless_function_returns_the_truth(pizza, prefix, value):
    lift = sl.explain(pizza, None, PIZZA_TREATMENTS, PIZZA_CONTROLS, model=value)
    truth = pizza[[f"{prefix}lift_{t}" for t in PIZZA_TREATMENTS]].to_numpy()
    assert_allclose(lift.values.to_numpy(), truth, atol=1e-10)
    assert_allclose(lift.base_values, pizza[prefix + "baseline"])
    assert lift.notes == []

    # Summary by a treatment column reports its levels, and by any other column of the data.
    assert_summary(sl.summary(lift), summary_by_hand(lift.values, is_on(pizza, PIZZA_TREATMENTS)))
    for by in ["campaign", "coupon", "push", "favorite", "household", "avg_basket", "orders_90d"]:
        assert_summary_by(lift, by)
    assert set(sl.summary(lift, by="campaign").index.get_level_values(0)) == {
        "meat_feast",
        "veggie_garden",
        "family_night",
    }


@pytest.mark.parametrize("prefix, value", PIZZA_TRUTH, ids=["spend", "probability"])
@pytest.mark.parametrize(
    "edges",
    [[("push", "coupon")], [("campaign", "coupon"), ("coupon", "push")], [("coupon", "campaign")]],
    ids=str,
)
def test_pizza_ordered_credit_matches_the_allowed_orderings(pizza, prefix, value, edges):
    lift = sl.explain(pizza, None, PIZZA_TREATMENTS, PIZZA_CONTROLS, model=value, structure=edges)
    before = {
        (PIZZA_TREATMENTS[a], PIZZA_TREATMENTS[b]) for a, b in closure(edges, PIZZA_TREATMENTS)
    }
    credit = pizza_shapley(pizza, value, before)
    assert_allclose(lift.values.to_numpy(), credit.to_numpy(), atol=1e-10)
    # The total is the same true lift, only its split moves.
    assert_allclose(lift.values.sum(axis=1), pizza[prefix + "lift"], atol=1e-10)
    moved = np.abs(credit.to_numpy() - pizza_shapley(pizza, value).to_numpy()).max()
    assert moved > 0.01


@pytest.mark.parametrize("prefix, value", PIZZA_TRUTH, ids=["spend", "probability"])
def test_pizza_pairs_match_the_interaction_index(pizza, prefix, value):
    lift = sl.explain(pizza, None, PIZZA_TREATMENTS, PIZZA_CONTROLS, model=value)
    assert len(lift.pairs) == 3
    assert lift.pairs.total_synergy.abs().is_monotonic_decreasing  # strongest pair first
    for pair in lift.pairs.itertuples():
        rows, total = pizza_synergy(pizza, value, pair.treatment_a, pair.treatment_b)
        assert pair.rows_with_both == rows
        assert_allclose(pair.total_synergy, total, atol=1e-8)
        assert_allclose(pair.synergy_per_row, total / rows, atol=1e-10)

    if prefix == "true_":  # the structure the data was built with, in dollars
        synergy = lift.pairs.set_index(["treatment_a", "treatment_b"]).total_synergy
        both = pizza[(pizza.push == 1) & pizza.coupon.notna()]
        # A push adds $3 times the coupon's dose curve, 1 - exp(-dollars / 4).
        assert_allclose(synergy["push", "coupon"], (3 * (1 - np.exp(-both.coupon / 4))).sum())
        assert synergy["coupon", "campaign"] < -1000  # a coupon on an order the campaign had won
        assert_allclose(synergy["push", "campaign"], 0, atol=1e-8)


def test_pizza_outcomes_are_centered_on_the_truth(pizza):
    # Within every observed on/off combination the noise averages to zero.
    combination = pd.Series(labels(is_on(pizza, PIZZA_TREATMENTS), PIZZA_TREATMENTS))
    for target, expected in [
        ("spend_30d", pizza.true_baseline + pizza.true_lift),
        ("ordered_30d", pizza.true_p_baseline + pizza.true_p_lift),
    ]:
        noise = (pizza[target] - expected).groupby(combination.to_numpy())
        assert len(noise) == 8
        assert (noise.mean().abs() < 4.5 * noise.std() / np.sqrt(noise.size())).all()


def test_a_randomized_experiment_measures_the_true_total_effect(experiment):
    # With coin-flip assignment a difference in means is the average effect of switching one
    # treatment on with the others as they fell. That needs no model, so it checks the truth
    # function against the simulated outcomes, the app-open path of the push included.
    for target, value in [
        ("spend_30d", datasets._pizza_spend),
        ("ordered_30d", datasets._pizza_order_probability),
    ]:
        y = experiment[target]
        for t, treated in [
            ("push", experiment.push == 1),
            ("coupon", experiment.coupon.notna()),
            ("campaign", experiment.campaign.notna()),
        ]:
            measured = y[treated].mean() - y[~treated].mean()
            error = np.sqrt(y[treated].var() / treated.sum() + y[~treated].var() / (~treated).sum())
            # Treated rows keep their own dose or campaign, so average the effect over them.
            with_it = value(experiment[treated])
            without = value(experiment[treated].assign(**{t: PIZZA_OFF[t]}))
            assert abs(measured - (with_it - without).mean()) < 4.5 * error, (target, t)
            if target == "spend_30d":
                assert 4.5 * error < 1  # tight enough to miss the $2 a push earns through opens


def test_app_opens_mediate_the_push_linearly(experiment):
    e = experiment
    raised = e.app_opens_30d[e.push == 1].mean() - e.app_opens_30d[e.push == 0].mean()
    assert_allclose(raised, 4, atol=0.1)

    # An extra open is worth the same $0.50 whether the customer opens the app a little or a
    # lot: luck in spend against luck in opens, within cells that share the causes of opens.
    cell = [e.orders_90d, e.app_user, e.push]
    open_luck = e.app_opens_30d - e.app_opens_30d.groupby(cell).transform("mean")
    spend_luck = e.spend_30d - e.true_baseline - e.true_lift
    slopes = [
        np.polyfit(open_luck[rows], spend_luck[rows], 1)[0]
        for rows in [open_luck < 0, open_luck >= 0]
    ]
    assert_allclose(slopes, 0.5, atol=0.15)


def test_targeting_confounds_the_naive_comparison(pizza, request):
    naive = pizza.spend_30d[pizza.push == 1].mean() - pizza.spend_30d[pizza.push == 0].mean()
    truth = pizza.true_lift_push[pizza.push == 1].mean()
    with_coupon = pizza.coupon.notna()
    naive_coupon = pizza.spend_30d[with_coupon].mean() - pizza.spend_30d[~with_coupon].mean()
    link = pizza[PIZZA_CONTROLS[:5]].corrwith(pizza.push).abs().max()
    if "randomized" in request.node.name:
        assert abs(naive - truth) < 1 and naive_coupon > 2 and link < 0.03
    else:
        assert naive - truth > 5 and naive_coupon < -2 and link > 0.2


def test_default_model_recovers_total_effects_from_targeted_data():
    pizza = sl.datasets.make_pizza()
    mediator = [("push", "app_opens_30d")]
    lift = sl.explain(
        pizza, "spend_30d", PIZZA_TREATMENTS, [*PIZZA_CONTROLS, "app_opens_30d"], structure=mediator
    )
    assert lift.controls == PIZZA_CONTROLS
    assert_lift_is_true(
        SimpleNamespace(values=lift.values.head(300), base_values=lift.base_values.head(300)),
        lift.model.predict,
        pizza.head(300),
        PIZZA_TREATMENTS,
        PIZZA_CONTROLS,
        observed=pizza,
    )
    on = is_on(pizza, PIZZA_TREATMENTS)
    for j, t in enumerate(PIZZA_TREATMENTS):
        truth = pizza[f"true_lift_{t}"][on[:, j]]
        estimate = lift.values[t][on[:, j]]
        assert abs(estimate.mean() - truth.mean()) < 0.75, t
        assert np.corrcoef(estimate, truth)[0, 1] > 0.6, t

    # Holding the mediator fixed hides the part of the push that works through app opens.
    held = sl.explain(pizza, "spend_30d", PIZZA_TREATMENTS, [*PIZZA_CONTROLS, "app_opens_30d"])
    push = pizza.push == 1
    assert held.values.push[push].mean() < pizza.true_lift_push[push].mean() - 1.5


# ---- what_if with the default model


@pytest.fixture(scope="module")
def pizza_lift():
    pizza = sl.datasets.make_pizza(4000)
    return sl.explain(pizza, "spend_30d", PIZZA_TREATMENTS, PIZZA_CONTROLS)


@pytest.mark.parametrize(
    "scenario",
    [{"coupon": 5}, {"campaign": "family_night"}, {"push": 1}, {"push": 1, "coupon": 10.0}],
    ids=str,
)
def test_what_if_on_pizza_is_the_model_scored_on_the_edited_rows(pizza_lift, scenario):
    pizza, model = pizza_lift.data, pizza_lift.model
    edited = pizza.assign(**scenario)
    result = sl.what_if(pizza_lift, **scenario)
    part = SimpleNamespace(values=result.values.head(250), base_values=result.base_values.head(250))
    assert_lift_is_true(
        part, model.predict, edited.head(250), PIZZA_TREATMENTS, PIZZA_CONTROLS, observed=pizza
    )
    frame = model_frame(edited, PIZZA_TREATMENTS, PIZZA_CONTROLS, pizza)
    assert_allclose(result.base_values + result.values.sum(axis=1), model.predict(frame))
    assert_allclose(result.base_values, pizza_lift.base_values)
    assert result.target == "spend_30d" and result.model is model

    # Support still counts the observed rows: nobody was observed outside the real data.
    seen = Counter(labels(is_on(pizza, PIZZA_TREATMENTS), PIZZA_TREATMENTS))
    assert result.support.rows.tolist() == [seen[c] for c in result.support.combination]
    assert not any("never off" in note for note in result.notes)  # it is off in the real data


@pytest.mark.parametrize(
    "t, off",
    [("coupon", None), ("campaign", None), ("push", 0), ("push", None), ("coupon", 0)],
    ids=str,
)
def test_what_if_off_on_pizza_is_the_model_scored_without_the_treatment(pizza_lift, t, off):
    # Includes push=None and coupon=0, the two spellings of "off" that are not the column's
    # own. The gradient boosting model never saw a null push or a $0 coupon.
    # See test_what_if_off_means_the_off_value_of_the_column.
    pizza, model = pizza_lift.data, pizza_lift.model
    result = sl.what_if(pizza_lift, **{t: off})
    assert (result.values[t] == 0).all()
    assert_allclose(result.base_values, pizza_lift.base_values)
    edited = pizza.assign(**{t: PIZZA_OFF[t]})
    frame = model_frame(edited, PIZZA_TREATMENTS, PIZZA_CONTROLS, pizza)
    assert_allclose(result.base_values + result.values.sum(axis=1), model.predict(frame))


def test_what_if_rejects_a_campaign_nobody_ran(pizza_lift):
    with pytest.raises(ValueError):
        sl.what_if(pizza_lift, campaign="meat_fest")


def test_what_if_on_top_of_a_what_if(pizza_lift):
    # The second what_if must read the off values and the support counts from the observed
    # data (lift.observed), not from the first scenario's rows, where coupon has no null left.
    together = sl.what_if(pizza_lift, coupon=5, push=1)
    in_steps = sl.what_if(sl.what_if(pizza_lift, coupon=5), push=1)
    assert_frame_equal(in_steps.data, together.data)
    assert_allclose(in_steps.values, together.values, atol=1e-9)
    assert_frame_equal(in_steps.support, together.support)


def test_what_if_rejects_a_name_that_is_not_a_treatment(pizza_lift):
    # A misspelled keyword must not become a new column of the data.
    with pytest.raises((ValueError, KeyError, TypeError)):
        sl.what_if(pizza_lift, cupon=5)
