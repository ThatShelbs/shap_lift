"""check: a second opinion on a Lift from a different estimator."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from .core import MIN_ROWS, _active, _is_number, _plain, what_if

MAX_ROWS = 100_000  # larger data is sampled down to this many rows
FOLDS = 5
RARE = 0.02  # a treated row with less than this chance of being untreated has no fair comparison


def check(lift):
    """Compare the model's average lift with a doubly robust estimate from the observed outcomes.

    A Lift is only as good as its outcome model. This function estimates the same averages in a
    way that also models who gets treated (AIPW, 5-fold cross-fitted), so an error in one of the
    two models can be corrected by the other. Both still assume that the controls cover all
    confounding. No check on the data can confirm that.

    The first row, "all treatments", asks what the whole bundle did for rows that got anything.
    The other rows ask what each treatment added on top of the others the row received. That
    is not the Shapley share: it leaves out the credit a treatment has to split.

    treated         rows that received it
    model_lift      average lift among them, according to lift.model
    robust_lift     the doubly robust estimate of the same average
    low, high       its 95% confidence interval
    agrees          is model_lift inside the interval?
    no_comparison   share of treated rows that had under a 2% chance of going untreated. For
                    these the lift rests on extrapolation.

    Estimates are null when fewer than 30 rows are treated or untreated. Data over 100,000
    rows is sampled. Works on a Lift from explain() with a target, not on a what_if.

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza(2_000)
    >>> controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    >>> lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    >>> list(sl.check(lift).index)
    ['all treatments', 'push', 'coupon', 'campaign']
    """
    if lift.target is None or lift.data is not lift.observed:
        raise ValueError("check needs observed outcomes: pass a Lift from explain() with a target.")
    if lift.data[lift.target].isna().any():
        raise ValueError(f"{lift.target} has missing values. Explain only the rows that have it.")

    # The model's answers: prediction as treated minus prediction with the treatment removed.
    active = _active(lift.data, lift.treatments)
    predicted = lift.base_values + lift.values.sum(axis=1)
    questions = {"all treatments": (active.any(axis=1), lift.treatments, lift.values.sum(axis=1))}
    for t in lift.treatments:
        without = what_if(lift, **{t: None})
        change = predicted - without.base_values - without.values.sum(axis=1)
        questions[t] = (active[t], [t], change)

    rows = np.arange(len(lift.data))
    if len(rows) > MAX_ROWS:
        rows = np.random.default_rng(0).choice(rows, MAX_ROWS, replace=False)
    X = lift.data[lift.controls + lift.treatments].iloc[rows].reset_index(drop=True)
    for c in X:
        X[c] = X[c].astype(float) if _is_number(X[c]) else X[c].astype("category")
    for t in lift.treatments:  # null is the one off value here, whatever the column used
        X[t] = X[t].where(active[t].to_numpy()[rows])
    y = _plain(lift.data[lift.target]).iloc[rows]
    # Same units as the model: a probability, unless it predicts the number itself.
    binary = hasattr(lift.model, "predict_proba") or not _is_number(y)
    y = (y == y.max()).to_numpy(float) if binary else y.to_numpy(float)

    folds = list(KFold(FOLDS, shuffle=True, random_state=0).split(X))
    Outcome = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    outcome_models = [_fit(Outcome, X.iloc[train], y[train]) for train, _ in folds]

    table = []
    for name, (treated, removed, change) in questions.items():
        a = treated.to_numpy()[rows]
        line = {
            "treatment": name,
            "treated": int(treated.sum()),
            "model_lift": change[treated].mean(),
        }
        if min(a.sum(), (~a).sum()) >= MIN_ROWS:
            others = X.drop(columns=removed)
            switched_off = X.assign(**dict.fromkeys(removed, np.nan)).astype(X.dtypes)
            untreated_outcome, chance = np.empty(len(X)), np.empty(len(X))
            for (train, test), outcome in zip(folds, outcome_models, strict=True):
                untreated_outcome[test] = _predict(outcome, switched_off.iloc[test])
                who = _fit(HistGradientBoostingClassifier, others.iloc[train], a[train])
                chance[test] = _predict(who, others.iloc[test])

            # Treated rows miss their untreated outcome by `error`. Untreated rows show how wrong
            # that prediction tends to be, weighted to look like the treated ones.
            error = y - untreated_outcome
            odds = chance / np.clip(1 - chance, RARE, None)
            weight = np.where(a, 1, -odds)
            robust = (weight * error).sum() / a.sum()
            influence = (weight * error - a * robust) / a.mean()
            margin = 1.96 * influence.std() / np.sqrt(len(a))
            line |= {
                "robust_lift": robust,
                "low": robust - margin,
                "high": robust + margin,
                "agrees": abs(line["model_lift"] - robust) <= margin,
                "no_comparison": (chance[a] > 1 - RARE).mean(),
            }
        table.append(line)
    columns = ["treated", "model_lift", "robust_lift", "low", "high", "agrees", "no_comparison"]
    return pd.DataFrame(table).set_index("treatment").reindex(columns=columns)


def _fit(Model, X, y):
    return Model(categorical_features="from_dtype", random_state=0).fit(X, y)


def _predict(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)
