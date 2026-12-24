"""Draws the banners and concept diagrams of the course into images/.

Run from the repository root: uv run python notebooks/art.py
"""

from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import shap_lift as sl
from shap_lift.datasets import _pizza_spend
from shap_lift.plots import GRAY, INK, MUTED, STYLE, UP

VIRIDIS, INFERNO = plt.colormaps["viridis"], plt.colormaps["inferno"]
NIGHT = "#0b0a1a"
BANNERS = {
    "01_which_promo_earned_it": ("Which Promo Earned It?", "Your first lift attribution"),
    "02_the_do_nothing_game": ("The Do-Nothing Game", "How Shapley values split a lift"),
    "03_a_real_experiment": ("A Real Experiment", "64,000 customers, two e-mails, one coin flip"),
    "04_dose_and_structure": ("Dose and Structure", "How much, and through which path?"),
    "05_can_you_trust_it": ("Can You Trust It?", "Checks, blind spots and speed"),
}


def banner(name, title, tagline):
    """Dots rising from a do-nothing line, a different draw for every notebook."""
    rng = np.random.default_rng(int(name[:2]))
    fig = plt.figure(figsize=(12, 3), dpi=150, facecolor=NIGHT, layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 12), ylim=(0, 3))
    ax.axis("off")
    lift = rng.gamma(2.2, 0.42, 1500)
    ax.scatter(rng.uniform(7, 11.6, 1500), 0.55 + lift, c=lift, cmap=INFERNO, s=7, lw=0, vmax=2.6)
    ax.plot([6.9, 11.7], [0.5, 0.5], color="white", lw=1)
    ax.text(11.7, 0.3, "nothing done", color="#b9bcc7", fontsize=8, ha="right", va="center")
    ax.text(0.6, 2.2, f"shap-lift  /  notebook {name[:2]}", color=INFERNO(0.8), fontsize=11)
    ax.text(0.6, 1.4, title, color="white", fontsize=28, fontweight="bold")
    ax.text(0.6, 0.85, tagline, color="#b9bcc7", fontsize=13)
    fig.savefig(f"images/{name}_banner.png")
    plt.close(fig)


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, title, detail, color):
    patch = FancyBboxPatch(
        (x - 1.15, y - 0.4),
        2.3,
        0.8,
        boxstyle="round,pad=0,rounding_size=0.12",
        fc=color,
        ec="none",
    )
    ax.add_patch(patch)
    ax.text(x, y + 0.13, title, color="white", ha="center", va="center", fontweight="bold")
    ax.text(x, y - 0.17, detail, color="white", ha="center", va="center", fontsize=8)
    return patch


def arrow(ax, a, b, bend=0.0, **style):
    centers = [(p.get_x() + p.get_width() / 2, p.get_y() + p.get_height() / 2) for p in (a, b)]
    style = {"color": INK, "lw": 1.5} | style
    connection = f"arc3,rad={bend}"
    ax.add_patch(
        FancyArrowPatch(*centers, patchA=a, patchB=b, arrowstyle="-|>", mutation_scale=14,
                        shrinkA=3, shrinkB=3, connectionstyle=connection, **style)
    )  # fmt: skip


def roles():
    fig, ax = canvas(9, 3)
    controls = box(ax, 1.5, 2.3, "Controls", "who they are", MUTED)
    treatments = box(ax, 1.5, 0.6, "Treatments", "what we did", UP)
    target = box(ax, 7.4, 1.45, "Target", "what we care about", VIRIDIS(0.2))
    arrow(ax, controls, target)
    arrow(ax, treatments, target, color=UP, lw=3)
    arrow(ax, controls, treatments)
    ax.text(1.65, 1.45, "decides who gets treated", color=MUTED, va="center", fontsize=9)
    ax.text(4.6, 2.2, "sets the starting point", color=MUTED, fontsize=9)
    ax.text(4.6, 0.55, "the lift we split", color=INK, fontsize=9, fontweight="bold")
    fig.savefig("images/diagram_roles.png")
    plt.close(fig)


def mediator():
    fig, ax = canvas(9, 2.7)
    push = box(ax, 1.4, 0.7, "push", "treatment", UP)
    opens = box(ax, 4.5, 2.1, "app_opens_30d", "mediator", INFERNO(0.6))
    spend = box(ax, 7.6, 0.7, "spend_30d", "target", VIRIDIS(0.2))
    arrow(ax, push, opens)
    arrow(ax, opens, spend)
    arrow(ax, push, spend)
    ax.text(4.5, 0.45, "direct: sells to app users", color=MUTED, ha="center", fontsize=9)
    ax.text(1.5, 1.6, "4 extra opens", color=MUTED, fontsize=9)
    ax.text(6.5, 1.6, "$0.50 per open", color=MUTED, fontsize=9)
    fig.savefig("images/diagram_mediator.png")
    plt.close(fig)


def game():
    """The eight what-if worlds of one pizza customer, with the true expected spend in each."""
    pizza = sl.datasets.make_pizza()
    everything = (pizza.push == 1) & (pizza.coupon == 10) & (pizza.campaign == "family_night")
    row = pizza[everything & (pizza.app_user == 1) & (pizza.household == 4)].head(1)
    off = {"push": 0, "coupon": np.nan, "campaign": None}
    places = {
        (): (1.3, 2.6),
        ("push",): (4.0, 4.3), ("coupon",): (4.0, 2.6), ("campaign",): (4.0, 0.9),
        ("push", "coupon"): (7.0, 4.3), ("push", "campaign"): (7.0, 2.6),
        ("coupon", "campaign"): (7.0, 0.9),
        ("push", "coupon", "campaign"): (9.7, 2.6),
    }  # fmt: skip
    fig, ax = canvas(11, 5)
    boxes = {}
    for on, (x, y) in places.items():
        spend = _pizza_spend(row.assign(**{t: off[t] for t in off if t not in on}))[0]
        name = " + ".join(on) if 0 < len(on) < 3 else "everything" if on else "nothing done"
        color = UP if len(on) == 3 else GRAY if not on else MUTED
        boxes[on] = box(ax, x, y, name, f"${spend:.2f}", color)
    path = [(), ("coupon",), ("push", "coupon"), ("push", "coupon", "campaign")]
    steps = {(path[i], path[i + 1]) for i in range(3)}
    for order in permutations(off):
        for i in range(3):
            step = tuple(tuple(t for t in off if t in order[:j]) for j in (i, i + 1))
            chosen = step in steps
            style = {"color": UP, "lw": 3} if chosen else {"color": "#c9cdd3", "lw": 1}
            arrow(ax, boxes[step[0]], boxes[step[1]], zorder=2 if chosen else 0, **style)
    fig.savefig("images/diagram_game.png")
    plt.close(fig)


with plt.rc_context(STYLE):
    for name, (title, tagline) in BANNERS.items():
        banner(name, title, tagline)
    roles()
    mediator()
    game()
