"""explain, summary and what_if: the pandas side of shap-lift."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import game

MIN_ROWS = 30  # a treatment combination observed in fewer rows than this is flagged as thin


@dataclass(repr=False, eq=False)
class Lift:
    """What explain() returns. Plain data. print(lift) gives a short report."""

    values: pd.DataFrame  # (rows, treatments) lift of each treatment, exactly 0 where it is off
    base_values: pd.Series  # prediction for each row with every treatment off
    data: pd.DataFrame  # the rows that were explained
    target: str | None
    treatments: list
    controls: list  # the controls the model uses (mediators removed)
    model: object
    structure: list  # (cause, effect) pairs as given
    pairs: pd.DataFrame  # synergy of each treatment pair among rows that got both
    support: pd.DataFrame  # every on/off combination the game evaluated, and how often it was seen
    notes: list

    def __repr__(self):
        unit = self.target or "the model output"
        if hasattr(self.model, "predict_proba"):
            unit = f"the probability of {unit}"
        report = [
            f"Conditional lift of {len(self.treatments)} treatments over doing nothing, "
            f"{len(self.data):,} rows, in units of {unit}.",
            "",
            summary(self).to_string(
                float_format=lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"
            ),
        ]
        if len(self.pairs):
            top = self.pairs.iloc[0]
            report += [
                "",
                f"Strongest synergy: {top.treatment_a} + {top.treatment_b}, "
                f"{top.synergy_per_row:+.3g} per row over {top.rows_with_both:,} rows with both.",
            ]
        report += ["", *[f"Note: {note}" for note in self.notes]]
        report.append(
            "Assumes no unmeasured confounding given the controls, every evaluated combination "
            "plausible for the row, controls measured before treatment, and no interference "
            "between rows."
        )
        return "\n".join(report)


def explain(data, target, treatments, controls, model=None, structure=None):
    """Split each row's predicted lift over doing nothing among the treatments it received.

    data        DataFrame, one row per unit (customer, account, ...)
    target      outcome column. Two unique values means a probability model. May be None when
                a model is given.
    treatments  columns for things you did. The type is read from the column: a number or bool
                is off when null or 0, anything else (a campaign name) is off when null.
    controls    columns measured before treatment that explain the target
    model       optional fitted estimator or function. It is called with a DataFrame of
                controls + treatments (numbers as floats, text as category dtype) and its
                predict_proba[:, 1], predict or return value is used, in that order of
                preference. By default a scikit-learn histogram gradient boosting model is
                fitted.
    structure   optional extra (cause, effect) column pairs on top of the basic structure
                (controls cause treatments and target, treatments cause target).
                ("push", "app_opens") marks the control app_opens as caused by a treatment: it
                is left out of the model so lifts are total effects. ("push", "coupon") between
                treatments gives shared credit to the cause.

    Returns a Lift. lift.values has one column per treatment, in target units (a probability
    for a two-valued target), and lift.base_values + lift.values.sum(axis=1) is the model's
    prediction for the row as observed.

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza()
    >>> controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    >>> lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    >>> lift.values.shape
    (20000, 3)
    >>> bool((lift.values.push[pizza.push == 0] == 0).all())
    True
    """
    treatments, structure, notes = list(treatments), list(structure or []), []

    # A control caused by a treatment (or by the target) is a mediator. Holding it fixed would
    # hide the part of the lift that flows through it, so it leaves the model.
    after = _downstream([*treatments, target], structure)
    mediators = [c for c in controls if c in after]
    if feedback := [(a, b) for a, b in structure if a in mediators and b in treatments]:
        raise ValueError(
            f"{feedback}: a column caused by one treatment that causes another treatment "
            "(treatment-confounder feedback) cannot be handled by one outcome model."
        )
    if mediators and model is not None:
        raise ValueError(
            f"{mediators} come after a treatment, so pass a model that does not use them."
        )
    if mediators:
        notes.append(
            f"Left {mediators} out of the model because the structure places them after a "
            "treatment. Lifts are total effects."
        )
    controls = [c for c in controls if c not in mediators]
    return _play(data, data, target, treatments, controls, model, structure, notes)


def what_if(lift, **treatments):
    """Score every row again under other treatment values, with the same model.

    Each keyword sets one treatment column for all rows. None switches it off. Treatments that
    are not named stay as observed. Returns a new Lift. Its support table still counts the
    rows of the original data, so it shows how far the scenario is from what was observed.

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza()
    >>> controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    >>> lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    >>> everyone = sl.what_if(lift, coupon=5)
    >>> nobody = sl.what_if(lift, coupon=None)
    >>> bool((nobody.values.coupon == 0).all())
    True
    """
    data = lift.data.assign(**treatments)
    return _play(
        data, lift.data, lift.target, lift.treatments, lift.controls, lift.model, lift.structure, []
    )


def summary(lift, by=None):
    """One row per treatment, largest total lift first.

    treated           rows that received the treatment
    share_treated     treated / rows
    total_lift        sum of the treatment's lift
    lift_per_treated  mean lift among treated rows
    p10, p90          spread of the lift among treated rows
    share_of_lift     total_lift / total lift of all treatments

    by is any column of lift.data, including a treatment such as a campaign name. It gives one
    block per level (and shares within the block). A number with more than 8 unique values is
    cut into quartiles.

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza()
    >>> controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    >>> lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    >>> list(sl.summary(lift).columns)[:4]
    ['treated', 'share_treated', 'total_lift', 'lift_per_treated']
    >>> sl.summary(lift, by="campaign").index.names
    FrozenList(['campaign', 'treatment'])
    """
    values = lift.values.where(_active(lift.data, lift.treatments))  # nan where not treated
    if by is None:
        return _summarize(values)
    level = lift.data[by]
    if is_numeric_dtype(level) and level.nunique() > 8:
        level = pd.qcut(level, 4, duplicates="drop")
    blocks = {name: _summarize(block) for name, block in values.groupby(level, observed=True)}
    return pd.concat(blocks, names=[by, "treatment"])


def _summarize(values):
    out = pd.DataFrame(
        {
            "treated": values.count(),
            "share_treated": values.count() / len(values),
            "total_lift": values.sum(),
            "lift_per_treated": values.mean(),
            "p10": values.quantile(0.1),
            "p90": values.quantile(0.9),
        }
    )
    out["share_of_lift"] = out.total_lift / out.total_lift.sum()
    return out.sort_values("total_lift", ascending=False).rename_axis("treatment")


def _downstream(columns, structure):
    """Every column reachable from `columns` by following cause -> effect pairs."""
    found = set()
    while new := {b for a, b in structure if a in found or a in columns} - found:
        found |= new
    return found


def _active(data, treatments):
    """Which treatments each row received. A number is off when null or 0, text when null."""
    on = data[treatments].notna()
    for t in treatments:
        if is_numeric_dtype(data[t]):
            on[t] &= data[t] != 0
    return on.astype(bool)


def _play(data, observed, target, treatments, controls, model, structure, notes):
    """Fit the default model if needed, play the game on `data`, and assemble the Lift.

    `observed` is the data the model learned from: it fixes the category codes, the off values
    and the support counts. It is `data` itself except in what_if.
    """
    columns, k = controls + treatments, len(treatments)
    categories = {
        c: pd.Categorical(observed[c]).categories
        for c in columns
        if not is_numeric_dtype(observed[c])
    }

    # One float matrix for the engine: numbers as they are, categories as codes, null as nan.
    X = np.empty((len(data), len(columns)))
    for j, c in enumerate(columns):
        if c in categories:
            codes = categories[c].get_indexer(data[c])  # -1 for null
            if (data[c].notna() & (codes < 0)).any():  # only a what_if can get here
                raise ValueError(f"{c} has a value that is not in the data the model saw.")
            X[:, j] = np.where(codes < 0, np.nan, codes)
        else:
            X[:, j] = data[c].to_numpy(float, na_value=np.nan)

    def frame(X):  # what a model sees: float columns, and category columns rebuilt from codes
        out = pd.DataFrame(X, columns=columns, copy=False)
        for c, levels in categories.items():
            codes = np.nan_to_num(X[:, columns.index(c)], nan=-1).astype(int)
            out[c] = pd.Categorical.from_codes(codes, levels)
        return out

    if model is None:
        binary = data[target].nunique() == 2
        Model = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
        model = Model(categorical_features="from_dtype", random_state=0)
        model.fit(frame(X), data[target])

    def predict(X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(frame(X))[:, 1]
        return np.asarray(getattr(model, "predict", model)(frame(X)), float)

    active = _active(data, treatments).to_numpy()
    seen = _active(observed, treatments)
    # Off is null where the column has nulls (always for text), else 0.
    off = np.array(
        [np.nan if t in categories or observed[t].isna().any() else 0.0 for t in treatments]
    )
    reach = {t: _downstream([t], structure) for t in treatments}
    if any(t in reach[t] for t in treatments):
        raise ValueError("The structure has a cycle among the treatments.")
    before = [  # (cause, effect) treatment positions, for ordered credit
        (i, j) for i, a in enumerate(treatments) for j, b in enumerate(treatments) if b in reach[a]
    ]

    phi, base, pair_sums, sampled, combos, evaluations = game.lift_values(
        predict, X, off, active, before
    )

    # Synergy: the Shapley interaction index, averaged over rows that got both treatments.
    both = active[~sampled].T.astype(int) @ active[~sampled]
    a, b = np.triu_indices(k, 1)
    pairs = pd.DataFrame(
        {
            "treatment_a": np.array(treatments)[a],
            "treatment_b": np.array(treatments)[b],
            "rows_with_both": both[a, b],
            "synergy_per_row": pair_sums[a, b] / np.maximum(both[a, b], 1),
            "total_synergy": pair_sums[a, b],
        }
    )
    pairs = pairs[pairs.rows_with_both > 0]
    pairs = pairs.sort_values("total_synergy", key=abs, ascending=False, ignore_index=True)

    # Support: was each combination the game asked the model about ever observed?
    bit = 1 << np.arange(k)
    rows_seen = pd.Series(seen.to_numpy() @ bit).value_counts()
    support = pd.DataFrame(
        {
            "combination": [
                " + ".join(t for i, t in enumerate(treatments) if c >> i & 1) or "none"
                for c in combos.tolist()
            ],
            "rows": rows_seen.reindex(combos, fill_value=0).to_numpy(),
            "evaluations": evaluations,
        }
    )
    support["thin"] = support.rows < MIN_ROWS
    support = support.sort_values("evaluations", ascending=False, ignore_index=True)

    thin = support.evaluations[support.thin].sum() / support.evaluations.sum()
    if thin > 0.05:
        notes.append(
            f"{thin:.0%} of model calls rest on treatment combinations observed in fewer than "
            f"{MIN_ROWS} rows, where the model extrapolates. See lift.support."
        )
    for t in seen.columns[seen.all()]:
        notes.append(f"{t} is never off in the data, so its lift rests on extrapolation.")
    if sampled.any():
        notes.append(
            f"{sampled.sum():,} rows have more than {game.MAX_EXACT} active treatments. Their "
            "values are sampled estimates and they are left out of lift.pairs."
        )

    return Lift(
        values=pd.DataFrame(phi, data.index, treatments),
        base_values=pd.Series(base, data.index, name="base_value"),
        data=data,
        target=target,
        treatments=treatments,
        controls=controls,
        model=model,
        structure=structure,
        pairs=pairs,
        support=support,
        notes=notes,
    )
