"""Example data: a simulation with known answers and two real randomized experiments."""

import hashlib
from io import BytesIO
from itertools import product
from math import factorial
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

OPEN_VALUE = 0.5  # dollars of spend each app open is worth


def _pizza_opens(customers):
    """Expected app opens in the next 30 days. A push earns 4 extra opens."""
    c = customers
    return 2 + 0.5 * c.orders_90d + 3 * c.app_user + 4 * c.push


def _pizza_spend(customers):
    """Expected 30-day spend of each customer under the treatments in the frame, without noise.

    This is the structural function behind make_pizza. Every treatment effect lives here.
    """
    c = customers
    dose = 1 - np.exp(-c.coupon.fillna(0) / 4)  # diminishing returns in coupon dollars
    baseline = 4 + 6 * c.orders_90d + 0.5 * c.avg_basket + 2 * c.household

    # Besides the app opens it earns, a push sells directly to customers who use the app.
    push_lift = 4 * c.push * c.app_user

    # Students and small-basket customers are the price sensitive ones.
    coupon_lift = dose * (6 + 8 * c.student - 0.1 * c.avg_basket)

    # A themed campaign works when it matches the customer's taste and annoys them otherwise.
    # Family night grows with the household.
    matched = ((c.campaign == "meat_feast") & (c.favorite == "meat")) | (
        (c.campaign == "veggie_garden") & (c.favorite == "veggie")
    )
    campaign_lift = np.select(
        [c.campaign == "family_night", matched, c.campaign.notna()],
        [2.5 * (c.household - 1), 9, -1],
        default=0,
    )

    synergy = 3 * c.push * dose  # the push reminds them the coupon exists
    cannibalized = -0.5 * dose * np.clip(campaign_lift, 0, None)  # coupon on an order already won
    return (
        baseline
        + OPEN_VALUE * _pizza_opens(c)
        + push_lift
        + coupon_lift
        + campaign_lift
        + synergy
        + cannibalized
    ).to_numpy()


def _pizza_order_probability(customers):
    """Probability of ordering in the next 30 days: a logistic curve over expected spend."""
    return 1 / (1 + np.exp(-(_pizza_spend(customers) - 37) / 10))


def _true_lift(customers, value):
    """Exact Shapley split of value(as treated) - value(nothing) among the three treatments."""
    off = {"push": 0, "coupon": np.nan, "campaign": None}
    v = {}  # value of each of the 8 on/off combinations, keyed by (push, coupon, campaign)
    for on in product([False, True], repeat=3):
        switched = {t: off[t] for t, keep in zip(off, on, strict=True) if not keep}
        v[on] = value(customers.assign(**switched))

    truth = {
        "baseline": v[False, False, False],
        "lift": v[True, True, True] - v[False, False, False],
    }
    for i, treatment in enumerate(off):
        credit = 0
        for others in product([False, True], repeat=2):  # the other two treatments, on or off
            weight = factorial(sum(others)) * factorial(2 - sum(others)) / factorial(3)
            with_it = others[:i] + (True,) + others[i:]
            without = others[:i] + (False,) + others[i:]
            credit += weight * (v[with_it] - v[without])
        truth[f"lift_{treatment}"] = credit
    return truth


def make_pizza(n=20_000, seed=0, randomized=False):
    """Simulate customers of a pizza delivery app, with the true lift of every treatment.

    Controls: orders_90d, avg_basket, household, student, app_user, favorite.
    Treatments: push (0 or 1), coupon (dollars off, null when none), campaign (a name, null
    when none).
    Mediator: app_opens_30d is counted after the push went out. A push raises it and it raises
    spend, so it is part of the push's effect and does not belong in the controls.
    Targets: spend_30d (dollars) and ordered_30d (0 or 1). They are two separate draws around
    the same expected spend, so a customer can have ordered_30d = 0 and spend above zero, and
    the noise makes a few spends negative.
    Truth: every column starting with "true_". true_lift_push, true_lift_coupon and
    true_lift_campaign split true_lift, the expected spend over true_baseline (no treatments).
    The true_p_ columns are the same split for the probability of ordering.

    By default the treatments are targeted, as they are in real operations: heavy users get
    pushes, lapsed customers and students get coupons, campaigns follow taste and household
    size. A raw treated versus untreated comparison is therefore wrong. randomized=True flips
    coins instead.

    >>> import shap_lift as sl
    >>> pizza = sl.datasets.make_pizza(2_000)
    >>> controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    >>> lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    >>> sl.summary(lift).index.name
    'treatment'
    """
    rng = np.random.default_rng(seed)

    # Controls: who the customer is before any treatment.
    orders_90d = rng.poisson(3, n)
    avg_basket = rng.gamma(6, 4, n).round(2)  # about $24
    household = rng.choice([1, 2, 3, 4, 5], n, p=[0.25, 0.30, 0.20, 0.15, 0.10])
    student = rng.binomial(1, 0.2, n)
    app_user = rng.binomial(1, 1 / (1 + np.exp(-(orders_90d - 3) / 2)))
    favorite = rng.choice(["pepperoni", "veggie", "meat", "hawaiian"], n, p=[0.4, 0.2, 0.25, 0.15])

    # Treatment assignment: columns of p_campaign are none, meat_feast, veggie_garden, family_night.
    if randomized:
        p_push = p_coupon = np.full(n, 0.5)
        p_campaign = np.tile([0.4, 0.2, 0.2, 0.2], (n, 1))
    else:
        p_push = 1 / (1 + np.exp(-(-1.5 + 0.4 * orders_90d + app_user)))  # heavy users
        p_coupon = 1 / (1 + np.exp(-(1 - 0.5 * orders_90d + 0.8 * student)))  # lapsed, students
        p_campaign = np.column_stack(
            [
                np.full(n, 0.4),
                0.15 + 0.3 * (favorite == "meat"),
                0.15 + 0.3 * (favorite == "veggie"),
                0.05 + 0.1 * household,
            ]
        )
        p_campaign /= p_campaign.sum(1, keepdims=True)
    push = rng.binomial(1, p_push)
    coupon = np.where(
        rng.binomial(1, p_coupon) == 1, rng.choice([2.0, 5.0, 10.0], n, p=[0.5, 0.3, 0.2]), np.nan
    )
    # One uniform draw per customer picks the campaign whose slice of [0, 1) it lands in.
    names = np.array([None, "meat_feast", "veggie_garden", "family_night"], dtype=object)
    draw = rng.random(n)[:, None]
    campaign = names[(draw > p_campaign.cumsum(axis=1)[:, :-1]).sum(axis=1)]

    pizza = pd.DataFrame(
        {
            "orders_90d": orders_90d,
            "avg_basket": avg_basket,
            "household": household,
            "student": student,
            "app_user": app_user,
            "favorite": favorite,
            "push": push,
            "coupon": coupon,
            "campaign": campaign,
        }
    )

    # Outcomes. App opens are a count around their expected value, and each open above or below
    # that value moves spend by OPEN_VALUE. The effect is linear, so the luck in app opens
    # cancels out of every lift.
    pizza["app_opens_30d"] = rng.poisson(_pizza_opens(pizza))
    luck = OPEN_VALUE * (pizza.app_opens_30d - _pizza_opens(pizza)) + rng.normal(0, 8, n)
    pizza["spend_30d"] = (_pizza_spend(pizza) + luck).round(2)
    pizza["ordered_30d"] = rng.binomial(1, _pizza_order_probability(pizza))

    for prefix, value in [("true_", _pizza_spend), ("true_p_", _pizza_order_probability)]:
        for name, column in _true_lift(pizza, value).items():
            pizza[prefix + name] = column
    return pizza


def load_hillstrom():
    """64,000 customers of an online shop, randomly sent a men's, a women's or no e-mail.

    Kevin Hillstrom's MineThatData e-mail challenge (2008). Controls: recency (months since the
    last purchase), history (dollars spent last year), history_segment, mens, womens (bought
    from that range last year), zip_code, newbie, channel. Treatment: email (null means none).
    Targets for the two weeks after: visit and conversion (0 or 1), spend (dollars).
    Downloaded once and kept in ~/.cache/shap_lift.
    """
    data = _download(
        "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz",
        "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f",
        compression="gzip",
    ).rename(columns={"segment": "email"})
    data["email"] = data.email.map({"Mens E-Mail": "mens", "Womens E-Mail": "womens"})
    data["zip_code"] = data.zip_code.replace("Surburban", "Suburban")  # typo in the original
    return data


def load_thornton():
    """2,825 people in rural Malawi offered a random cash amount to pick up an HIV test result.

    Rebecca Thornton, "The Demand for, and Impact of, Learning HIV Status", American Economic
    Review 2008. Controls: distance (km to the results center), age, hiv2004 (1 if positive,
    0 if negative, and -1 on a few rows, which the source does not explain), village.
    Treatment: cash (dollars, 0 means no incentive). Target: got_results (0 or 1). Rows with
    missing values are dropped. Downloaded once and kept in ~/.cache/shap_lift.
    """
    data = _download(
        "https://vincentarelbundock.github.io/Rdatasets/csv/causaldata/thornton_hiv.csv",
        "02f6ddae15abbd80aa9f56872a922cca4bcbba4ea0af1eac5fcce062df079522",
    )
    names = {
        "villnum": "village",
        "distvct": "distance",
        "age": "age",
        "hiv2004": "hiv2004",
        "tinc": "cash",
        "got": "got_results",
    }
    return data[list(names)].rename(columns=names).dropna().reset_index(drop=True)


def _download(url, sha256, **read_options):
    """Read a CSV from the web, keeping a copy. The checksum makes sure the data is unchanged."""
    path = Path.home() / ".cache" / "shap_lift" / url.split("/")[-1]
    content = path.read_bytes() if path.exists() else urlopen(url).read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"{url} does not match the expected data. Delete {path} if it exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return pd.read_csv(BytesIO(content), **read_options)
