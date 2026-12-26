"""shap-lift: SHAP for treatments.

For every row, split the model's predicted lift over doing nothing among the treatments the
row received.

    import shap_lift as sl

    pizza = sl.datasets.make_pizza()
    controls = ["orders_90d", "avg_basket", "household", "student", "app_user", "favorite"]
    lift = sl.explain(pizza, "spend_30d", ["push", "coupon", "campaign"], controls)
    print(lift)
"""

from . import datasets, plots
from .check import check
from .core import Lift, explain, summary, what_if

__all__ = ["Lift", "check", "datasets", "explain", "plots", "summary", "what_if"]
