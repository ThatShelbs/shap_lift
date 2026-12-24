"""The engine against textbook definitions computed the slow way."""

from itertools import combinations, permutations
from math import factorial

import numpy as np
import pytest

from shap_lift import game


def brute_force(v, m, before=()):
    """Textbook Shapley values of one game: average each player's step over every ordering
    that respects `before`. v[c] is the value of the coalition with bit pattern c."""
    phi, count = np.zeros(m), 0
    for order in permutations(range(m)):
        if any(order.index(a) > order.index(b) for a, b in before):
            continue
        c = 0
        for j in order:
            phi[j] += v[c | 1 << j] - v[c]
            c |= 1 << j
        count += 1
    return phi / count


def brute_force_pair(v, m, i, j):
    """Shapley interaction index of players i and j straight from its definition."""
    others = [p for p in range(m) if p not in (i, j)]
    total = 0
    for size in range(m - 1):
        for S in combinations(others, size):
            s = sum(1 << p for p in S)
            weight = factorial(size) * factorial(m - size - 2) / factorial(m - 1)
            total += weight * (v[s | 1 << i | 1 << j] - v[s | 1 << i] - v[s | 1 << j] + v[s])
    return total


def make_game(n, k, rate=0.6, seed=0):
    """Random rows and a nonlinear model with treatment interactions. Two controls come first.
    Treatments alternate between the two off encodings, 0 and nan."""
    rng = np.random.default_rng(seed)
    off = np.where(np.arange(k) % 2 == 0, 0.0, np.nan)
    active = rng.random((n, k)) < rate
    T = np.where(active, rng.integers(1, 4, (n, k)), off)
    X = np.hstack([rng.normal(size=(n, 2)), T])
    coef, mix = rng.normal(size=k), rng.normal(size=(k, k))

    def predict(X):
        t = np.nan_to_num(X[:, 2:])
        return X[:, 0] + np.sin(t @ coef + X[:, 1]) + np.einsum("ni,ij,nj->n", t, mix, t) / k

    return predict, X, np.arange(2, 2 + k), off, active


def value_table(predict, x, treat_cols, off, on):
    """v[c] for one row: the model with only the active treatments in coalition c left on."""
    players = np.flatnonzero(on)
    calls = np.tile(x, (2 ** len(players), 1))
    for c in range(len(calls)):
        for j, p in enumerate(players):
            if not c >> j & 1:
                calls[c, treat_cols[p]] = off[p]
    return predict(calls), players


def brute_force_rows(predict, X, treat_cols, off, active, before=()):
    phi = np.zeros(active.shape)
    for i in range(len(X)):
        v, players = value_table(predict, X[i], treat_cols, off, active[i])
        on = players.tolist()
        local = [(on.index(a), on.index(b)) for a, b in before if a in on and b in on]
        phi[i, players] = brute_force(v, len(players), local)
    return phi


# ---- weights


@pytest.mark.parametrize("m", range(1, 7))
def test_weights_match_permutation_shapley(m):
    v = np.random.default_rng(m).normal(size=2**m)
    assert np.allclose(v @ game.shapley_weights(m), brute_force(v, m))


def test_weights_sum_to_efficiency():
    for m in range(9):
        total = game.shapley_weights(m).sum(1)  # phi.sum() = v(all) - v(none)
        assert np.allclose(total[1:-1], 0)
        assert m == 0 or (np.isclose(total[0], -1) and np.isclose(total[-1], 1))


def test_ordered_credit_two_players():
    # v(none), v(A), v(B), v(A and B). A causes B, so A enters first and B takes the rest.
    v = np.array([0, 1, 2, 4.5])
    assert np.allclose(v @ game.shapley_weights(2, [(0, 1)]), [1.0, 3.5])
    assert np.allclose(v @ game.shapley_weights(2), [1.75, 2.75])


@pytest.mark.parametrize(
    "m, before",
    [(3, [(0, 1)]), (4, [(0, 1), (1, 3)]), (5, [(0, 1), (0, 4), (2, 3)]), (5, [(4, 0), (0, 2)])],
)
def test_ordered_weights_match_allowed_orderings(m, before):
    v = np.random.default_rng(m).normal(size=2**m)
    phi = v @ game.shapley_weights(m, before)
    assert np.allclose(phi, brute_force(v, m, before))
    assert np.isclose(phi.sum(), v[-1] - v[0])


@pytest.mark.parametrize("m", range(2, 7))
def test_pair_weights_match_interaction_index(m):
    v = np.random.default_rng(m).normal(size=2**m)
    index = v @ game.pair_weights(m)  # one entry per pair, in the order of combinations()
    expected = [brute_force_pair(v, m, i, j) for i, j in combinations(range(m), 2)]
    assert np.allclose(index, expected)


def test_pair_of_two_is_together_minus_solo():
    v = np.array([0, 1, 2, 4.5])
    assert np.allclose(v @ game.pair_weights(2), [4.5 - 1 - 2])


# ---- exact values


@pytest.mark.parametrize("k", [1, 2, 3, 6])
def test_exact_matches_brute_force(k):
    predict, X, treat_cols, off, active = make_game(60, k, seed=k)
    phi, base, _, sampled, _, _ = game.lift_values(predict, X, off, active)
    assert np.allclose(phi, brute_force_rows(predict, X, treat_cols, off, active))
    assert not sampled.any()

    # Efficiency: base + values is the prediction as observed, base is everything off.
    assert np.allclose(base + phi.sum(1), predict(X))
    everything_off = X.copy()
    everything_off[:, treat_cols] = off
    assert np.allclose(base, predict(everything_off))
    # Null players: a treatment that is off gets exactly zero.
    assert np.all(phi[~active] == 0)


def test_duplicated_treatments_share_equally():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, (200, 1)).astype(float)
    X = np.hstack([rng.normal(size=(200, 1)), t, t, rng.integers(0, 2, (200, 1))])

    def predict(X):  # columns 1 and 2 enter the model in the same way
        return X[:, 0] + np.exp(X[:, 1] + X[:, 2]) * (1 + X[:, 3])

    phi, *_ = game.lift_values(predict, X, np.zeros(3), X[:, 1:] != 0)
    assert np.allclose(phi[:, 0], phi[:, 1], rtol=0, atol=1e-12)
    assert phi[:, 0].any()


def test_additive_model_returns_solo_effects_and_no_synergy():
    rng = np.random.default_rng(0)
    T = rng.integers(0, 3, (300, 4)).astype(float)
    X = np.hstack([rng.normal(size=(300, 1)), T])
    slopes = np.array([1.0, -2.0, 0.5, 3.0])
    phi, base, pair_sums, *_ = game.lift_values(
        lambda X: X[:, 0] + X[:, 1:] @ slopes, X, np.zeros(4), T != 0
    )
    assert np.allclose(phi, T * slopes)
    assert np.allclose(base, X[:, 0])
    assert np.allclose(pair_sums, 0)


def test_two_treatments_split_the_synergy_in_half():
    X = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])

    def predict(X):  # solo effects 3 and 5, and 4 more when both are on
        return 10 + 3 * X[:, 0] + 5 * X[:, 1] + 4 * X[:, 0] * X[:, 1]

    phi, base, pair_sums, *_ = game.lift_values(predict, X, np.zeros(2), X != 0)
    assert np.allclose(phi, [[3 + 2, 5 + 2], [3, 0], [0, 5], [0, 0]])
    assert np.allclose(base, 10)
    assert np.allclose(pair_sums, [[0, 4], [0, 0]])  # one row has both, stored at [a, b], a < b


def test_pair_sums_match_brute_force():
    predict, X, treat_cols, off, active = make_game(80, 5, seed=3)
    _, _, pair_sums, *_ = game.lift_values(predict, X, off, active)
    expected = np.zeros((5, 5))
    for i in range(len(X)):
        v, players = value_table(predict, X[i], treat_cols, off, active[i])
        for a, b in combinations(range(len(players)), 2):
            expected[players[a], players[b]] += brute_force_pair(v, len(players), a, b)
    assert np.allclose(pair_sums, expected)


def test_chunk_size_and_row_order_do_not_matter(monkeypatch):
    predict, X, treat_cols, off, active = make_game(500, 5, seed=1)
    phi, base, pair_sums, _, combos, evaluations = game.lift_values(predict, X, off, active)

    monkeypatch.setattr(game, "CHUNK", 50)
    small = game.lift_values(predict, X, off, active)
    assert np.allclose(small[0], phi, atol=1e-12)
    assert np.allclose(small[1], base, atol=1e-12)
    assert np.allclose(small[2], pair_sums, atol=1e-9)
    assert np.array_equal(small[4], combos) and np.array_equal(small[5], evaluations)
    monkeypatch.undo()

    shuffle = np.random.default_rng(0).permutation(len(X))
    shuffled = game.lift_values(predict, X[shuffle], off, active[shuffle])
    assert np.allclose(shuffled[0], phi[shuffle], atol=1e-12)
    assert np.allclose(shuffled[1], base[shuffle], atol=1e-12)


def test_evaluations_count_every_model_call():
    predict, X, treat_cols, off, active = make_game(300, 4, seed=2)
    calls = []

    def counting(X):
        calls.append(len(X))
        return predict(X)

    *_, combos, evaluations = game.lift_values(counting, X, off, active)
    assert evaluations.sum() == sum(calls) == (2 ** active.sum(1)).sum()
    # A combination is evaluated once for every row whose own combination contains it.
    pattern = active @ (1 << np.arange(4))
    for c, count in zip(combos, evaluations, strict=True):
        assert count == (pattern & c == c).sum()


# ---- ordered credit


def test_ordered_credit_matches_allowed_orderings():
    predict, X, treat_cols, off, active = make_game(120, 4, seed=5)
    before = [(0, 1), (1, 3), (0, 3)]
    plain, base, *_ = game.lift_values(predict, X, off, active)
    phi, base_ordered, *_ = game.lift_values(predict, X, off, active, before)
    assert np.allclose(phi, brute_force_rows(predict, X, treat_cols, off, active, before))
    assert np.allclose(phi.sum(1), plain.sum(1)) and np.allclose(base_ordered, base)

    constrained = (active[:, [0, 1, 3]].sum(1) >= 2) & (active.sum(1) >= 2)
    assert np.allclose(phi[~constrained], plain[~constrained])
    assert not np.allclose(phi[constrained], plain[constrained])


def test_ordered_rows_are_never_sampled(monkeypatch):
    monkeypatch.setattr(game, "MAX_EXACT", 2)
    monkeypatch.setattr(game, "N_PAIRS", 1)
    predict, X, treat_cols, off, active = make_game(200, 5, rate=0.8, seed=6)
    before = [(0, 1)]
    phi, _, _, sampled, _, _ = game.lift_values(predict, X, off, active, before)
    needs_order = active[:, 0] & active[:, 1]
    assert sampled.any() and not sampled[needs_order].any()
    assert np.array_equal(sampled, ~needs_order & (active.sum(1) >= 3))
    exact = brute_force_rows(predict, X, treat_cols, off, active, before)
    assert np.allclose(phi[~sampled], exact[~sampled])


# ---- sampled values


def test_sampler_is_efficient_and_converges_to_exact(monkeypatch):
    # Force sampling on small games so brute force can check it.
    monkeypatch.setattr(game, "MAX_EXACT", 3)
    monkeypatch.setattr(game, "N_PAIRS", 2)
    predict, X, treat_cols, off, _ = make_game(3, 6, seed=7)
    active = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 0, 1]], bool)
    X[:, treat_cols] = np.where(active, 2.0, off)
    exact = brute_force_rows(predict, X, treat_cols, off, active)

    # The seed is fixed, so copies of a row are its independent replications.
    copies = 4000
    phi, base, _, sampled, _, evaluations = game.lift_values(
        predict, np.repeat(X, copies, 0), off, np.repeat(active, copies, 0)
    )
    assert sampled.all()
    assert evaluations.sum() == copies * sum(2 + 2 * 2 * (m - 1) for m in (6, 5, 4))
    assert np.allclose(base + phi.sum(1), np.repeat(predict(X), copies))
    assert np.all(phi[~np.repeat(active, copies, 0)] == 0)

    phi = phi.reshape(3, copies, 6)
    noise = phi.std(1)
    assert noise[active].min() > 0.001  # single estimates really are noisy
    assert np.all(np.abs(phi.mean(1) - exact) <= 4 * noise / np.sqrt(copies))


def test_default_limits_sample_only_large_games():
    predict, X, treat_cols, off, active = make_game(40, 10, rate=0.9, seed=8)
    phi, base, pair_sums, sampled, _, evaluations = game.lift_values(predict, X, off, active)
    m = active.sum(1)
    assert np.array_equal(sampled, m > game.MAX_EXACT) and sampled.any() and not sampled.all()
    calls = np.where(sampled, 2 + 2 * game.N_PAIRS * (m - 1), 2.0**m)
    assert evaluations.sum() == calls.sum()
    assert np.allclose(base + phi.sum(1), predict(X))
    exact = brute_force_rows(predict, X[~sampled], treat_cols, off, active[~sampled])
    assert np.allclose(phi[~sampled], exact)
