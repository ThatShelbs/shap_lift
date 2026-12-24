"""explain, summary and what_if: the pandas side of shap-lift."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype, is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import game

MIN_ROWS = 30  # a treatment combination observed in fewer rows than this is flagged as thin


@dataclass(eq=False)  # == between two Lifts would compare DataFrames cell by cell
class Lift:
    """What explain() returns. Plain data. print(lift) gives a short report.

    values       DataFrame (rows x treatments), the lift of each treatment, exactly 0 where off
    base_values  Series, the prediction for each row with every treatment off
    data         the rows that were explained
    observed     the rows as they were observed. The same as data, except after what_if.
    target       as given
    treatments   as given
    controls     the controls the model uses (mediators removed)
    model        the fitted default model, or yours
    structure    (cause, effect) pairs as given
    pairs        one row per treatment pair that occurs together: treatment_a, treatment_b,
                 rows_with_both, synergy_per_row, total_synergy. Synergy is the lift of both
                 together minus the two solo lifts (the Shapley interaction index when more
                 treatments are on), strongest first. Ordered credit does not change it.
    support      one row per on/off combination the model was asked about: combination,
                 rows (how often it was observed), evaluations (model calls), thin
                 (rows < 30). It counts on/off patterns, not amounts or campaign names.
    notes        plain-language warnings, also printed in the report
    """

    values: pd.DataFrame
    base_values: pd.Series
    data: pd.DataFrame
    observed: pd.DataFrame
    target: str | None
    treatments: list[str]
    controls: list[str]
    model: object
    structure: list[tuple[str, str]]
    pairs: pd.DataFrame
    support: pd.DataFrame
    notes: list[str]

    def __repr__(self):
        unit = self.target or "the model output"
        if self.target and hasattr(self.model, "predict_proba"):
            # The class that sorts last: 1, True, "yes".
            unit = f"the probability that {unit} is {_plain(self.observed[unit]).max()}"
        report = [
            f"Conditional lift of {', '.join(self.treatments)} over doing nothing, "
            f"{len(self.data):,} rows, in units of {unit}.",
            "",
            summary(self).to_string(
                float_format=lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}",
                formatters={"treated": "{:,}".format},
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
        report += [
            "Assumes no unmeasured confounding given the controls, every evaluated combination "
            "plausible for the row,",
            "controls measured before treatment, and no interference between rows.",
        ]
        return "\n".join(report)


def explain(data, target, treatments, controls, model=None, structure=None):
    """Split each row's predicted lift over doing nothing among the treatments it received.

    data        DataFrame, one row per unit (customer, account, ...)
    target      outcome column. With two unique values a classifier is fitted and lifts are in
                probability of the value that sorts last (1, True). May be None when a model
                is given.
    treatments  list of columns for things you did. The type is read from the column: a number
                or bool is off when null or 0, anything else (a campaign name) is off when
                null, so "no" as text counts as a treatment.
    controls    list of columns measured before treatment that explain the target
    model       optional fitted estimator or function. It is called with a DataFrame of
                controls + treatments (numbers as floats, text as category dtype) and its
                predict_proba[:, 1], predict or return value is used, in that order of
                preference. By default a scikit-learn histogram gradient boosting model is
                fitted.
    structure   optional extra (cause, effect) column pairs on top of the basic structure
                (controls cause treatments and target, treatments cause target).
                ("push", "app_opens") marks the control app_opens as caused by a treatment: it
                is left out of the model so lifts are total effects. ("push", "coupon") between
                treatments credits push first: on rows with both, push gets the lift it would
                earn without the coupon and the coupon gets the rest, synergy included.

    A treatment is switched off by writing null if its column has nulls, else 0, and every
    off cell reaches the model as that one value. The default model remembers its off values.
    With your own model they are read from the rows you pass, so rows that are all treated
    switch off with 0.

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
    treatments = list(treatments)
    structure = list(structure or [])
    notes = []

    # A control caused by a treatment (or by the target) is a mediator. Holding it fixed would
    # hide the part of the lift that flows through it, so it leaves the model.
    after = _downstream([*treatments, target], structure)
    mediators = [c for c in controls if c in after]
    feedback = [m for m in mediators if _downstream([m], structure) & set(treatments)]
    if feedback:
        raise ValueError(
            f"{feedback}: a control that is caused by one treatment and causes another "
            "(treatment-confounder feedback) cannot be handled by one outcome model. Explain "
            "the later treatment on its own, or drop the pair if the link is weak."
        )
    if mediators and model is not None:
        raise ValueError(
            f"{mediators} come after a treatment and your model cannot be refitted without "
            "them. Fit it without these columns and leave them out of controls."
        )
    if mediators:
        notes.append(
            f"Left {mediators} out of the model because the structure places them after a "
            "treatment or the target. Lifts are total effects."
        )
    controls = [c for c in controls if c not in mediators]
    return _play(data, data, target, treatments, controls, model, structure, notes)


def what_if(lift, /, **treatments):
    """Score every row again under other treatment values, with the same model.

    Each keyword sets one treatment column: one value for all rows, or one value per row.
    None or 0 switches it off. Treatments that are not named stay as they are. Returns a new
    Lift. Its support table still counts the rows as observed, so it shows how far the
    scenario is from the data. For a column name that is not a Python name use
    sl.what_if(lift, **{"email sent": 1}).

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza(2_000)
    >>> controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    >>> lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    >>> everyone = sl.what_if(lift, coupon=5)
    >>> nobody = sl.what_if(lift, coupon=None)
    >>> bool((nobody.values.coupon == 0).all())
    True
    """
    unknown = sorted(set(treatments) - set(lift.treatments))
    if unknown:
        raise ValueError(f"{unknown} are not treatments. Choose from {lift.treatments}.")
    data = lift.data.assign(**treatments)
    return _play(
        data,
        lift.observed,
        lift.target,
        lift.treatments,
        lift.controls,
        lift.model,
        lift.structure,
        [],
    )


def summary(lift, by=None):
    """One row per treatment, largest total lift first.

    treated           rows that received the treatment
    share_treated     treated / rows
    total_lift        sum of the treatment's lift
    lift_per_treated  mean lift among treated rows
    p10, p90          spread of the lift among treated rows
    share_of_lift     total_lift / total lift of all treatments. Reads as a share only when
                      all lifts have the same sign.

    by is any column of lift.data, including a treatment such as a campaign name. It gives one
    block per level, with shares within the block. Rows where by is null are left out. A
    number with more than 8 unique values is cut into quartiles.

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza(2_000)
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


def _is_number(column):
    """Numbers and booleans, including True / False / None kept as Python objects."""
    return is_numeric_dtype(column) or (column.dtype == object and infer_dtype(column) == "boolean")


def _plain(column):
    """A category column as ordinary values, which can be compared with each other."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        return column.astype(column.cat.categories.dtype)
    return column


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
        if _is_number(data[t]):
            on[t] &= data[t] != 0
    return on.astype(bool)  # nullable columns give pandas "boolean", numpy wants bool


def _play(data, observed, target, treatments, controls, model, structure, notes):
    """Fit the default model if needed, play the game on `data`, and assemble the Lift.

    `observed` is the data as it was observed: it fixes the column types, the category
    levels, the off values and the support counts. It is `data` itself except in what_if.
    """
    columns, k = controls + treatments, len(treatments)

    # Treatment -> treatment pairs, as (cause, effect) positions for ordered credit.
    reach = {t: _downstream([t], structure) for t in treatments}
    for t in treatments:
        if t in reach[t]:
            raise ValueError(f"The structure has a cycle through {t}. Remove one of its pairs.")
    before = [
        (i, j) for i, a in enumerate(treatments) for j, b in enumerate(treatments) if b in reach[a]
    ]

    # One float matrix for the engine: numbers as they are, categories as codes, null as nan.
    dtypes = {c: pd.Categorical(observed[c]).dtype for c in columns if not _is_number(observed[c])}
    X = np.empty((len(data), len(columns)))
    for j, c in enumerate(columns):
        if c in dtypes:
            codes = dtypes[c].categories.get_indexer(data[c])  # -1 for null
            if (data[c].notna() & (codes < 0)).any():  # only a what_if can get here
                raise ValueError(
                    f"{c} has a value the model never saw. "
                    f"Use one of {list(dtypes[c].categories)} or None."
                )
            X[:, j] = np.where(codes < 0, np.nan, codes)
        else:
            X[:, j] = data[c].to_numpy(float, na_value=np.nan)

    # Off is null where the observed column has nulls (always for text), else 0. The default
    # model carries the off values it was fitted with, so it reads new rows the same way.
    # Every off cell gets that one value: a column may hold both zeros and nulls.
    active = _active(data, treatments).to_numpy()
    seen = _active(observed, treatments)
    fitted_off = getattr(model, "off_values_", {})
    off = np.array(
        [
            fitted_off.get(t, np.nan if t in dtypes or observed[t].isna().any() else 0.0)
            for t in treatments
        ]
    )
    X[:, -k:] = np.where(active, X[:, -k:], off)

    def frame(X):  # what a model sees: float columns, and category columns rebuilt from codes
        out = pd.DataFrame(X, columns=columns, copy=False)
        for c, dtype in dtypes.items():
            codes = np.nan_to_num(X[:, columns.index(c)], nan=-1).astype(int)
            out[c] = pd.Categorical.from_codes(codes, dtype=dtype)
        return out

    if model is None:
        # A two-valued target is modeled as the probability of its larger value.
        y = _plain(data[target])
        binary = y.nunique(dropna=False) == 2
        Model = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
        model = Model(categorical_features="from_dtype", random_state=0)
        model.fit(frame(X), y == y.max() if binary else y)
        model.off_values_ = dict(zip(treatments, off.tolist(), strict=True))

    def predict(X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(frame(X))[:, 1]
        if hasattr(model, "predict"):
            return np.asarray(model.predict(frame(X)), float)
        return np.asarray(model(frame(X)), float)

    phi, base, pair_sums, sampled, combos, evaluations = game.lift_values(
        predict, X, off, active, before
    )

    # Synergy: the Shapley interaction index, averaged over rows that got both treatments.
    both = active[~sampled].T.astype(int) @ active[~sampled]
    a, b = np.triu_indices(k, 1)
    together = both[a, b] > 0
    a, b = a[together], b[together]
    names = np.array(treatments, object)
    pairs = pd.DataFrame(
        {
            "treatment_a": names[a],
            "treatment_b": names[b],
            "rows_with_both": both[a, b],
            "synergy_per_row": pair_sums[a, b] / both[a, b],
            "total_synergy": pair_sums[a, b],
        }
    ).sort_values("total_synergy", key=abs, ascending=False, ignore_index=True)

    # Support: how often was each combination the game asked the model about observed?
    keys = np.concatenate([game.pack(combos), game.pack(seen.to_numpy())])
    where = np.unique(keys, return_inverse=True)[1]
    rows_seen = np.bincount(where[len(combos) :], minlength=where.max() + 1)
    support = pd.DataFrame(
        {
            "combination": [" + ".join(names[c]) or "none" for c in combos],
            "rows": rows_seen[where[: len(combos)]],
            "evaluations": evaluations,
        }
    )
    support["thin"] = support.rows < MIN_ROWS
    support = support.sort_values(["evaluations", "rows"], ascending=False, ignore_index=True)

    thin_share = support.evaluations[support.thin].sum() / support.evaluations.sum()
    if thin_share > 0.05:
        notes.append(
            f"{thin_share:.0%} of model calls rest on treatment combinations observed in fewer "
            f"than {MIN_ROWS} rows, where the model extrapolates. See lift.support."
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
        observed=observed,
        target=target,
        treatments=treatments,
        controls=controls,
        model=model,
        structure=structure,
        pairs=pairs,
        support=support,
        notes=notes,
    )
