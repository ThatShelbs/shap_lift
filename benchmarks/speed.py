"""How long explain() takes with the default model. Run: uv run python benchmarks/speed.py

Prints one line per (rows, treatments): the model calls the game made, seconds for explain()
including the model fit, and seconds for the lift values alone when the fitted model is passed
back in.
"""

import time

import numpy as np
import pandas as pd

import shap_lift as sl

CONTROLS = [f"x{i}" for i in range(6)]


def make_data(n, k, seed=0):
    """Six numeric controls and k treatments that cycle through flag, amount and named."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(n, 6)), columns=CONTROLS)
    y = data.x0 + np.sin(data.x1) + 0.5 * data.x2 * data.x3 + rng.normal(scale=0.5, size=n)
    for j, rate in enumerate(np.linspace(0.5, 0.1, k)):
        on = rng.random(n) < rate
        y += on * (1 + 0.5 * data[CONTROLS[j % 6]]) / (1 + j)
        if j % 3 == 0:
            data[f"t{j}"] = on.astype(int)
        elif j % 3 == 1:
            data[f"t{j}"] = np.where(on, rng.gamma(2, 50, n).round(), np.nan)
        else:
            data[f"t{j}"] = np.where(on, rng.choice(["a", "b", "c"], n), None)
    return data.assign(y=y)


print(f"{'rows':>9} {'treatments':>10} {'model calls':>12} {'explain s':>9} {'lift s':>7}")
for n, k in [
    (10_000, 3),
    (10_000, 10),
    (100_000, 3),
    (100_000, 10),
    (1_000_000, 3),
    (1_000_000, 6),
]:
    data = make_data(n, k)
    treatments = [f"t{j}" for j in range(k)]
    start = time.perf_counter()
    lift = sl.explain(data, "y", treatments, CONTROLS)
    with_fit = time.perf_counter() - start
    start = time.perf_counter()
    sl.explain(data, None, treatments, CONTROLS, model=lift.model)
    lift_only = time.perf_counter() - start
    calls = lift.support.evaluations.sum()
    print(f"{n:>9,} {k:>10} {calls:>12,} {with_fit:>9.1f} {lift_only:>7.1f}")
