"""Charts for a Lift. Every function returns a matplotlib Figure.

In a notebook the figure shows itself when it is the last line of a cell. To keep it, call
fig.savefig("name.png"). Colors mean the same thing in every chart: teal lifts, orange hurts,
gray is context.
"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex

from .core import _active, _is_number, summary, what_if

UP = to_hex(plt.colormaps["viridis"](0.55))
DOWN = to_hex(plt.colormaps["inferno"](0.65))
INK, MUTED, GRAY = "#1f2328", "#59636e", "#8b929b"
STYLE = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, so charts look the same everywhere
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c9cdd3",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.titlesize": 10,
    "axes.titlecolor": MUTED,
    "axes.titlelocation": "left",
    "grid.color": "#e6e8eb",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "figure.constrained_layout.use": True,
}
FOOTER = "Lift is measured against the same row with every treatment switched off."
DOTS = 600  # most dots drawn per treatment in swarm
SAMPLE = 500  # rows scored at every amount in dose


@plt.rc_context(STYLE)
def bar(lift):
    """Rank the treatments: total lift on the left, lift per treated row on the right."""
    s = summary(lift).iloc[::-1]  # the largest total ends up on top
    scale, unit = _units(lift)
    y = np.arange(len(s))
    colors = _colors(s.total_lift)
    # A total of probabilities is a count of extra outcomes, so it is not turned into points.
    total_unit = f"extra rows with {lift.target or 'the outcome'}" if scale == 100 else unit

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 1.9 + 0.5 * len(s)), sharey=True)
    left.barh(y, s.total_lift, height=0.5, color=colors)
    for i, v in enumerate(s.total_lift):
        _tip(left, v, i, _signed(v))
    left.set_title(f"Total lift ({total_unit})")
    left.set_yticks(y, [f"{t}\n{n:,} treated" for t, n in s.treated.items()])

    right.hlines(y, s.p10 * scale, s.p90 * scale, color=colors, lw=3, alpha=0.4)
    right.scatter(s.lift_per_treated * scale, y, s=60, color=colors, edgecolor="white", zorder=3)
    for i, v in enumerate(s.lift_per_treated * scale):
        right.annotate(_signed(v), (v, i), (0, 9), textcoords="offset points", ha="center")
    right.set_title(f"Lift per treated row ({unit})")
    right.set_ylim(-0.6, len(s) - 0.35)

    for ax in (left, right):
        _value_axis(ax)
        ax.margins(x=0.18)
    top, best = s.total_lift.abs().idxmax(), s.lift_per_treated.abs().idxmax()
    verb = "raises" if s.total_lift[top] >= 0 else "lowers"
    title = f"{top} {verb} {lift.target or 'the outcome'} the most in total"
    if top == best:
        title += " and per treated row"
    return _finish(fig, title, "Dot: average. Line: the middle 80% of treated rows.")


@plt.rc_context(STYLE)
def swarm(lift, color=None):
    """The spread of lift among treated rows, one dot per row.

    color is an optional numeric column of lift.data, such as a control, that tints the dots.
    """
    order = summary(lift).index[::-1]
    active = _active(lift.data, lift.treatments)
    scale, unit = _units(lift)
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(8, 1.8 + 0.85 * len(order)))
    for i, t in enumerate(order):
        rows = np.flatnonzero(active[t])
        if len(rows) == 0:
            continue
        x = lift.values[t].to_numpy()[rows] * scale
        shown = rng.choice(len(rows), min(len(rows), DOTS), replace=False)
        ax.plot([x.mean()] * 2, [i - 0.44, i + 0.44], color=INK, lw=1.5, zorder=3)
        dots = {"color": _colors(x[shown])}
        if color:
            tint = lift.data[color].astype(float)
            dots = {"c": tint.to_numpy()[rows][shown], "plotnonfinite": True}
            dots["cmap"] = plt.colormaps["viridis"].with_extremes(bad="#c9cdd3")  # missing: gray
            dots |= dict(zip(("vmin", "vmax"), tint.quantile([0.02, 0.98]), strict=True))
        points = ax.scatter(x[shown], i + _spread(x[shown]), s=8, lw=0, **dots)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel(f"Lift ({unit})")
    _value_axis(ax)
    if color:
        bar = fig.colorbar(points, ax=ax, aspect=30, shrink=0.7, pad=0.02)
        bar.outline.set_visible(False)
        bar.set_label(color)
    subtitle = f"One dot per treated row, at most {DOTS} per treatment. Black tick: the average."
    return _finish(fig, "The same treatment does not lift everyone equally", subtitle)


@plt.rc_context(STYLE)
def waterfall(lift, row):
    """One row's walk from its do-nothing prediction to its prediction as treated.

    row is a position, counting from 0.
    """
    scale, unit = _units(lift)
    on = _active(lift.data, lift.treatments).iloc[row]
    steps = lift.values.iloc[row][on].sort_values(key=abs) * scale  # largest step on top
    if steps.empty:
        raise ValueError(f"Row {row} received no treatment, so there is no lift to show.")
    base = lift.base_values.iloc[row] * scale
    end = base + steps.sum()
    y = np.arange(len(steps))
    after = base + steps[::-1].cumsum()[::-1]
    before = after - steps

    fig, ax = plt.subplots(figsize=(8, 2.5 + 0.5 * len(steps)))
    ax.barh(y, steps, left=before, height=0.5, color=_colors(steps))
    for i in y[1:]:  # each step starts where the one above it ended
        ax.plot([after.iloc[i]] * 2, [i - 0.75, i - 0.25], color=GRAY, lw=1)
    ax.axvline(base, color=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.axvline(end, color=INK, lw=1.2, zorder=0)
    ends = ("right", "left") if end >= base else ("left", "right")
    for x, name, ha in ((base, "nothing done", ends[0]), (end, "as treated", ends[1])):
        shift = 5 if ha == "left" else -5
        text = f"{name}\n{_number(x)}"
        ax.annotate(text, (x, len(steps) - 0.5), (shift, 0), textcoords="offset points", ha=ha)
    for i, v in enumerate(steps):  # a column of values on the right never collides with the bars
        ax.text(1.01, i, _signed(v), transform=ax.get_yaxis_transform(), va="center")

    cells = lift.data.iloc[row]
    names = [
        t if cells[t] in (0, 1) else f"{t} = {cells[t]:g}" if _is_number(lift.data[t])
        else f"{t} = {cells[t]}"
        for t in steps.index
    ]  # fmt: skip
    ax.set_yticks(y, names)
    ax.set_ylim(-0.6, len(steps) + 0.35)
    low, high = min(before.min(), after.min()), max(before.max(), after.max())
    room = 0.25 * (high - low)  # for the two labels at the top
    ax.set_xlim(low - room, high + room)
    ax.set_xlabel("Prediction" if scale == 1 else "Predicted probability (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x")
    title = f"The treatments move this row from {_number(base)} to {_number(end)}"
    return _finish(fig, title, f"Row {row} ({unit}). Each bar is one treatment's share.")


@plt.rc_context(STYLE)
def scatter(lift, treatment, control):
    """Who responds? The lift of one treatment against a control, treated rows only.

    Rows where the control is missing are left out. A text control shows its 12 largest levels.
    """
    on = (_active(lift.data, [treatment])[treatment] & lift.data[control].notna()).to_numpy()
    if not _is_number(lift.data[control]):
        on = (
            on
            & lift.data[control].isin(lift.data[control][on].value_counts().index[:12]).to_numpy()
        )
    scale, unit = _units(lift)
    y = lift.values[treatment][on].to_numpy() * scale
    x = lift.data[control][on]
    shown = np.random.default_rng(0).permutation(len(y))[:3000]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    if _is_number(x) and x.nunique() > 12:
        x = x.to_numpy(float)
        ax.scatter(x[shown], y[shown], s=8, lw=0, color=GRAY, alpha=0.3)
        groups = pd.Series(y).groupby(pd.qcut(x, 12, duplicates="drop"), observed=True)
        at = pd.Series(x).groupby(pd.qcut(x, 12, duplicates="drop"), observed=True).mean()
        ax.fill_between(at, groups.quantile(0.1), groups.quantile(0.9), color=UP, alpha=0.15, lw=0)
        low, high = np.nanquantile(x, [0.005, 0.995])
        ax.set_xlim(low - 0.03 * (high - low), high + 0.03 * (high - low))
    else:  # a few levels: one column of dots each, names sorted by their average
        groups = pd.Series(y).groupby(x.to_numpy())
        levels = groups.mean().index if _is_number(x) else groups.mean().sort_values().index
        at = np.arange(len(levels))
        column = pd.Index(levels).get_indexer(x)
        jitter = np.random.default_rng(1).uniform(-0.25, 0.25, len(y))
        ax.scatter((column + jitter)[shown], y[shown], s=8, lw=0, color=GRAY, alpha=0.3)
        ax.vlines(at, groups.quantile(0.1)[levels], groups.quantile(0.9)[levels], color=UP, lw=2)
        ax.set_xticks(at, [f"{level:g}" if _is_number(x) else level for level in levels])
        groups = pd.Series(y).groupby(pd.Categorical(x, levels), observed=False)
    ax.plot(at, groups.mean(), color=UP, lw=2.2, marker="o", ms=6, mec="white")
    if not _is_number(lift.data[control]):
        ax.lines[-1].set_linestyle("none")  # names have no order to connect
    ax.axhline(0, color=INK, lw=0.8)
    ax.grid(axis="y")
    ax.set_xlabel(control)
    ax.set_ylabel(f"Lift of {treatment} ({unit})")
    subtitle = f"Gray: treated rows. Teal: average and middle 80% at each level of {control}."
    return _finish(fig, f"How the lift of {treatment} changes with {control}", subtitle)


@plt.rc_context(STYLE)
def dose(lift, treatment):
    """What if every row got the same amount? Lift of an amount treatment at each amount."""
    observed = lift.observed[treatment]
    observed = observed[observed.notna() & (observed != 0)].to_numpy(float)
    # A few distinct amounts are scored as they are. Many are scored on an even grid.
    grid = np.unique(observed)
    if len(grid) > 12:
        grid = np.linspace(grid[0], grid[-1], 30)
    scale, unit = _units(lift)
    rows = lift.data.sample(min(SAMPLE, len(lift.data)), random_state=0)

    # Score all amounts in one go: the sampled rows repeated once per amount.
    repeated = pd.concat([rows] * len(grid), ignore_index=True)
    amounts = {treatment: np.repeat(grid, len(rows))}
    scenario = what_if(replace(lift, data=repeated), **amounts)
    curves = scenario.values[treatment].to_numpy().reshape(len(grid), len(rows)) * scale
    grid = np.concatenate([[0], grid])
    curves = np.vstack([np.zeros(len(rows)), curves])  # no treatment, no lift
    order = grid.argsort()  # amounts can be negative, such as a price change
    grid, curves = grid[order], curves[order]
    mean = curves.mean(1)

    fig, (ax, below) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, height_ratios=[5, 1])
    ax.plot(grid, curves[:, :40], color=GRAY, lw=0.6, alpha=0.35)
    ax.fill_between(grid, *np.quantile(curves, [0.1, 0.9], axis=1), color=UP, alpha=0.18, lw=0)
    ax.plot(grid, mean, color=UP, lw=2.4, marker="o", ms=5, mec="white")
    ax.axhline(0, color=INK, lw=0.8)
    ax.annotate(_signed(mean[-1]), (grid[-1], mean[-1]), (8, 0), textcoords="offset points",
                va="center", fontweight="bold")  # fmt: skip
    ax.grid(axis="y")
    ax.set_ylabel(f"Lift of {treatment} ({unit})")
    below.hist(observed, bins=60, color=GRAY)
    below.set_yticks([])
    below.spines["left"].set_visible(False)
    below.set_ylabel("rows", rotation=0, ha="right", va="center")
    below.set_xlabel(f"{treatment} (bars: how many rows received each amount)")
    subtitle = (
        f"{len(rows):,} rows set to each amount. Teal: average and middle 80%. Gray: 40 rows."
    )
    return _finish(fig, f"How the lift of {treatment} changes with the amount", subtitle)


@plt.rc_context(STYLE)
def synergy(lift):
    """Which treatments help or hurt each other? Synergy of the strongest pairs, at most 15."""
    if lift.pairs.empty:
        raise ValueError("No row received two treatments, so there is no synergy to show.")
    scale, unit = _units(lift)
    pairs = lift.pairs.head(15).sort_values("synergy_per_row")
    value = pairs.synergy_per_row.to_numpy() * scale
    none = abs(value).max() < 1e-9 * abs(lift.values.to_numpy() * scale).max()
    if none:  # an additive model leaves only rounding error
        value = np.zeros(len(value))
    fig, ax = plt.subplots(figsize=(8, 1.9 + 0.5 * len(pairs)))
    ax.barh(range(len(pairs)), value, height=0.5, color=_colors(value))
    for i, v in enumerate(value):
        _tip(ax, v, i, _signed(v))
    names = pairs.treatment_a + " + " + pairs.treatment_b
    rows = [f"{name}\n{n:,} rows" for name, n in zip(names, pairs.rows_with_both, strict=True)]
    ax.set_yticks(range(len(pairs)), rows)
    ax.set_xlabel(f"Synergy per row that got both ({unit})")
    _value_axis(ax)
    ax.margins(x=0.18)
    top = lift.pairs.iloc[0]
    verb = "strengthen" if top.synergy_per_row > 0 else "weaken"
    title = f"{top.treatment_a} and {top.treatment_b} {verb} each other"
    if none:
        title = "The treatments neither help nor hurt each other"
    return _finish(fig, title, "Lift of the pair together minus the lift of each one alone.")


@plt.rc_context(STYLE)
def segments(lift, by):
    """Lift per treated row in each segment, as small multiples (the 12 largest segments)."""
    s = summary(lift, by)
    scale, unit = _units(lift)
    order = summary(lift).index[::-1]
    overall = summary(lift).lift_per_treated[order] * scale
    levels = list(s.index.unique(0))
    if len(levels) > 12:
        levels = s.treated.groupby(level=0, observed=True).sum().nlargest(12).index

    columns = min(4, len(levels))
    lines = -(-len(levels) // columns)
    size = (max(8, 2.6 * columns), 1.5 + lines * (0.8 + 0.4 * len(order)))
    fig, axes = plt.subplots(lines, columns, figsize=size, sharex=True, sharey=True, squeeze=False)
    y = np.arange(len(order))
    for ax, level in zip(axes.flat, levels, strict=False):
        part = s.loc[level].reindex(order)
        value = part.lift_per_treated * scale
        ax.vlines(overall, y - 0.3, y + 0.3, color=GRAY, lw=2)
        ax.hlines(y, 0, value, color=_colors(value), lw=2, alpha=0.4)
        ax.scatter(value, y, s=45, color=_colors(value), zorder=3)
        ax.set_title(_level_name(level), color=INK)
        _value_axis(ax)
    for ax in axes.flat[len(levels) :]:
        ax.set_visible(False)
    axes[0, 0].set_yticks(y, order)
    axes[0, 0].set_ylim(-0.6, len(order) - 0.4)
    subtitle = f"Lift per treated row ({unit}). Dot: this segment. Gray tick: all rows."
    return _finish(fig, f"Lift by {by}", subtitle)


def _units(lift):
    """Probabilities are shown as percentage points."""
    if hasattr(lift.model, "predict_proba"):
        return 100, "percentage points"
    return 1, lift.target or "model output"


def _colors(values):
    return np.where(np.asarray(values) >= 0, UP, DOWN)


def _number(x):
    text = f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.1f}" if abs(x) >= 1 else f"{x:.2g}"
    return text.replace("-", "\N{MINUS SIGN}")


def _signed(x):
    return ("+" if x > 0 else "") + _number(x)


def _level_name(level):
    """Quartiles from summary(by=) are intervals, written here as "16.9 to 22.6"."""
    if isinstance(level, pd.Interval):
        return f"{level.left:,.4g} to {level.right:,.4g}"
    return str(level)


def _tip(ax, value, y, text):
    """Write a value just past the end of its bar."""
    side = 1 if value >= 0 else -1
    ha = "left" if value >= 0 else "right"
    ax.annotate(text, (value, y), (5 * side, 0), textcoords="offset points", ha=ha, va="center")


def _value_axis(ax):
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.locator_params(axis="x", nbins=5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.10g}".replace("-", "\N{MINUS SIGN}"))
    ax.tick_params(axis="y", labelcolor=INK)


def _spread(x):
    """Vertical offsets that fan out dots sharing the same place on the x axis."""
    bins = np.round(90 * (x - x.min()) / (np.ptp(x) or 1))
    place = pd.Series(x).groupby(bins).cumcount().to_numpy()  # 0, 1, 2, ... within a bin
    offset = np.ceil(place / 2) * np.where(place % 2, 1, -1)
    return 0.4 * offset / max(abs(offset).max(), 12)


def _finish(fig, title, subtitle):
    """Title, subtitle and footer flush with the left edge, above and below the axes."""
    height = fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0.3 / height, 1, 1 - 1.0 / height))
    size = min(14, 95 * fig.get_figwidth() / len(title))  # long treatment names still fit
    fig.text(0.012, 1 - 0.12 / height, title, fontsize=size, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.42 / height, subtitle, color=MUTED, va="top")
    fig.text(0.012, 0.1 / height, FOOTER, fontsize=8, color=MUTED)
    plt.close(fig)  # a notebook would otherwise draw the figure twice
    return fig
