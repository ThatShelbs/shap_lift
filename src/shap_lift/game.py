"""The numpy engine: Shapley values where the players are a row's active treatments.

A coalition is a set of players that are switched on. Coalition number c holds player j
when bit j of c is set, so 0 is "everything off" and 2^m - 1 is "everything on".
"""

from math import factorial

import numpy as np

MAX_EXACT = 8  # rows with up to this many active treatments get exact values (2^m model calls)
N_PAIRS = 10  # beyond that, each row samples this many orderings and walks each one both ways
CHUNK = 2**17  # model calls sent to the model in one batch


def coalitions(m):
    """(2^m, m) table of booleans: is player j inside coalition c?"""
    return (np.arange(2**m)[:, None] >> np.arange(m) & 1).astype(bool)


def shapley_weights(m, before=()):
    """(2^m, m) matrix W such that phi = V @ W, where V[:, c] is the value of coalition c.

    A player's credit is the value it adds when it joins, averaged over orderings of the m
    players. `before` lists (cause, effect) player pairs. Only orderings where every cause joins
    ahead of its effect are averaged, which hands shared credit to the cause (asymmetric Shapley
    values, Frye et al. 2020). With no pairs this is the classic Shapley weighting.
    """
    full = 2**m - 1
    need = [sum(1 << a for a, b in before if b == j) for j in range(m)]  # who must join before j
    steps = [  # every legal move: player j joins coalition c
        (c, j) for c in range(2**m) for j in range(m) if not c >> j & 1 and need[j] & ~c == 0
    ]
    ways_in = np.zeros(2**m)  # number of legal orderings that build coalition c from nothing
    ways_in[0] = 1
    for c, j in steps:
        ways_in[c | 1 << j] += ways_in[c]
    ways_out = np.zeros(2**m)  # number of legal orderings that finish the game from c
    ways_out[full] = 1
    for c, j in reversed(steps):
        ways_out[c] += ways_out[c | 1 << j]

    W = np.zeros((2**m, m))
    for c, j in steps:
        share = ways_in[c] * ways_out[c | 1 << j] / ways_in[full]  # orderings using this move
        W[c | 1 << j, j] += share
        W[c, j] -= share
    return W


def pair_weights(m):
    """(2^m, pairs) matrix W such that V @ W is the Shapley interaction index of every pair.

    Columns follow np.triu_indices(m, 1). For players i and j the index averages
    v(S + i + j) - v(S + i) - v(S + j) + v(S) over coalitions S of the other players, with
    weight |S|! (m - |S| - 2)! / (m - 1)!. With two players that is the lift of both together
    minus the two solo lifts.
    """
    inside = coalitions(m)
    i, j = np.triu_indices(m, 1)
    f = np.array([factorial(n) for n in range(m + 1)], float)
    others = inside.sum(1)[:, None] - inside[:, i] - inside[:, j]  # |S|
    sign = np.where(inside[:, i] == inside[:, j], 1, -1)
    return sign * f[others] * f[m - others - 2] / f[m - 1]


def lift_values(predict, X, off, active, before=()):
    """Split each row's lift over "all treatments off" among the treatments it received.

    predict  function from a float matrix (rows, d) to predictions (rows,)
    X        (n, d) float matrix, controls first and the k treatments in the last k columns
    off      (k,) the value that switches each treatment off (0 or nan)
    active   (n, k) booleans, which treatments each row received
    before   (cause, effect) pairs of treatment positions that get ordered credit

    Returns
    phi          (n, k) Shapley values, exactly 0 where a treatment is off
    base         (n,) prediction with every treatment off
    pair_sums    (k, k) interaction index of each treatment pair (a < b), summed over exact rows
    sampled      (n,) booleans, rows estimated from sampled orderings
    combos       on/off combinations sent to the model, as bit patterns over the k treatments
    evaluations  how many model calls used each combination
    """
    n, k = active.shape
    bit = 1 << np.arange(k)
    pattern = active @ bit  # which treatments are on, as one number per row
    m_row = active.sum(1)
    players = np.argsort(~active, axis=1, kind="stable")  # active treatments first, in order

    ordered = np.zeros(n, bool)  # rows holding both ends of a cause -> effect pair
    for a, b in before:
        ordered |= active[:, a] & active[:, b]
    budget = 2 + 2 * N_PAIRS * (m_row - 1)  # model calls a sampled row costs
    sampled = (m_row > MAX_EXACT) & (2.0**m_row > budget) & ~ordered

    phi, base, pair_sums = np.zeros((n, k)), np.empty(n), np.zeros(k * k)
    seen = []
    rng = np.random.default_rng(0)

    # Rows with m active treatments play the same 2^m game, so they are scored together.
    group = 2 * m_row + sampled
    for g in np.unique(group):
        rows_m = np.flatnonzero(group == g)
        m, sample = divmod(int(g), 2)
        e = int(budget[rows_m[0]]) if sample else 2**m  # model calls per row
        step = max(1, CHUNK // e)
        for start in range(0, len(rows_m), step):
            rows = rows_m[start : start + step]
            nc, pl = len(rows), players[rows, :m]

            # inside[.., c, j]: is the row's j-th active treatment on in its c-th model call?
            if sample:
                # place[.., j] is when player j joins a random ordering. The calls are: nothing,
                # everything, each prefix of the ordering, each prefix of the reversed ordering.
                place = np.argsort(rng.random((nc, N_PAIRS, m)), axis=2)
                prefix = (place[:, :, None, :] < np.arange(1, m)[:, None]).reshape(nc, -1, m)
                ends = np.zeros((nc, 2, m), bool)
                ends[:, 1] = True
                inside = np.concatenate([ends, prefix, ~prefix], axis=1)
            else:
                inside = coalitions(m)  # every coalition, the same for all rows

            # Every call starts as the observed row. Only the switched-off cells change.
            combo = (inside @ bit[pl][:, :, None])[:, :, 0]  # treatments on in each call, as bits
            switched_off = active[rows][:, None, :] & (combo[:, :, None] & bit == 0)
            calls = np.repeat(X[rows], e, axis=0)
            np.copyto(calls.reshape(nc, e, -1)[:, :, -k:], off, where=switched_off)
            V = predict(calls).reshape(nc, e)
            base[rows] = V[:, 0]
            seen.append(np.unique(combo, return_counts=True))

            if sample:
                # Walk each ordering forward and backward, crediting each player the step it adds.
                lo, hi = (np.broadcast_to(V[:, c, None, None], (nc, N_PAIRS, 1)) for c in (0, 1))
                mid = V[:, 2:].reshape(nc, 2, N_PAIRS, m - 1)
                forward = np.diff(np.concatenate([lo, mid[:, 0], hi], axis=2), axis=2)
                backward = -np.diff(np.concatenate([hi, mid[:, 1], lo], axis=2), axis=2)
                credit = np.take_along_axis((forward + backward) / 2, place, axis=2)
                phi[rows[:, None], pl] = credit.mean(1)
            else:
                phi[rows[:, None], pl] = V @ shapley_weights(m)
                # Ordered credit: the legal orderings depend on which treatments are on.
                for p in np.unique(pattern[rows][ordered[rows]]):
                    r = pattern[rows] == p
                    on = pl[r][0].tolist()
                    pairs = [(on.index(a), on.index(b)) for a, b in before if a in on and b in on]
                    phi[rows[r][:, None], pl[r]] = V[r] @ shapley_weights(m, pairs)
                i, j = np.triu_indices(m, 1)
                pair = (pl[:, i] * k + pl[:, j]).ravel()
                pair_sums += np.bincount(pair, (V @ pair_weights(m)).ravel(), k * k)

    combos, where = np.unique(np.concatenate([s[0] for s in seen]), return_inverse=True)
    evaluations = np.bincount(where, np.concatenate([s[1] for s in seen])).astype(int)
    return phi, base, pair_sums.reshape(k, k), sampled, combos, evaluations
