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
    return ((np.arange(2**m)[:, None] >> np.arange(m)) & 1).astype(bool)


def shapley_weights(m, before=()):
    """(2^m, m) matrix W such that phi = V @ W, where V[:, c] is the value of coalition c.

    A player's credit is the value it adds when it joins, averaged over orderings of the m
    players. `before` lists (cause, effect) player pairs. Only orderings where every cause joins
    ahead of its effect are averaged, so a cause is credited with what it adds before its
    effects are on, and what the two make or lose together goes to the effect (asymmetric
    Shapley values, Frye et al. 2020). With no pairs this is the classic Shapley weighting.
    """
    full = 2**m - 1
    need = [sum(1 << a for a, b in before if b == j) for j in range(m)]  # who must join before j
    steps = [  # every legal move: player j is outside coalition c, its causes are inside
        (c, j) for c in range(2**m) for j in range(m) if not (c >> j) & 1 and (need[j] & ~c) == 0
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


def pack(on):
    """One sortable key per row of an on/off table, so that equal rows can be counted.

    Up to 64 columns fit one integer, which sorts fastest. More columns become raw bytes.
    """
    bits = np.packbits(on, axis=-1)
    size = -(-bits.shape[-1] // 8) * 8  # bytes, rounded up to whole 64-bit words
    padded = np.zeros((*bits.shape[:-1], size), np.uint8)
    padded[..., : bits.shape[-1]] = bits
    return padded.view(np.uint64 if size == 8 else f"V{size}")[..., 0]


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
    combos       (c, k) booleans, the distinct on/off combinations sent to the model
    evaluations  (c,) how many model calls used each combination
    """
    n, k = active.shape
    n_active = active.sum(1)
    players = np.argsort(~active, axis=1, kind="stable")  # active treatments first, in order

    ordered = np.zeros(n, bool)  # rows holding both ends of a cause -> effect pair
    for a, b in before:
        ordered |= active[:, a] & active[:, b]
    budget = 2 + 2 * N_PAIRS * (n_active - 1)  # model calls a sampled row costs
    sampled = (n_active > MAX_EXACT) & (2.0**n_active > budget) & ~ordered

    phi, base, pair_sums = np.zeros((n, k)), np.empty(n), np.zeros(k * k)
    asked = []  # per chunk: the combinations sent to the model and how often
    rng = np.random.default_rng(0)

    # Rows with m active treatments play the same 2^m game, so they are scored together.
    # A group is one m, sampled or not, packed into one number.
    group = 2 * n_active + sampled
    for g in np.unique(group).tolist():
        group_rows = np.flatnonzero(group == g)
        m, sample = divmod(g, 2)
        e = 2 + 2 * N_PAIRS * (m - 1) if sample else 2**m  # model calls per row
        if not sample:
            W, W_pairs = shapley_weights(m), pair_weights(m)
            W_ordered = {}  # ordered credit weights, by the cause -> effect pairs in play
        step = max(1, CHUNK // e)
        for start in range(0, len(group_rows), step):
            rows = group_rows[start : start + step]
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
            on = np.zeros((nc, e, k), bool)  # the same table over all k treatments
            np.put_along_axis(on, pl[:, None, :], inside, axis=2)

            # Every call starts as the observed row. Only the switched-off cells change.
            calls = np.repeat(X[rows], e, axis=0)
            switched_off = active[rows][:, None, :] & ~on
            np.copyto(calls.reshape(nc, e, -1)[:, :, -k:], off, where=switched_off)
            V = predict(calls).reshape(nc, e)
            base[rows] = V[:, 0]
            asked.append(np.unique(pack(on), return_counts=True))

            if sample:
                # Walk each ordering forward and backward, crediting each player the step it adds.
                lo = np.broadcast_to(V[:, 0, None, None], (nc, N_PAIRS, 1))  # nothing on
                hi = np.broadcast_to(V[:, 1, None, None], (nc, N_PAIRS, 1))  # everything on
                mid = V[:, 2:].reshape(nc, 2, N_PAIRS, m - 1)
                forward = np.diff(np.concatenate([lo, mid[:, 0], hi], axis=2), axis=2)
                backward = -np.diff(np.concatenate([hi, mid[:, 1], lo], axis=2), axis=2)
                credit = np.take_along_axis((forward + backward) / 2, place, axis=2)
                phi[rows[:, None], pl] = credit.mean(1)
            else:
                phi[rows[:, None], pl] = V @ W
                # Ordered credit: the legal orderings depend on which treatments are on.
                _, kind = np.unique(pack(active[rows]), return_inverse=True)
                for i in np.unique(kind[ordered[rows]]):
                    r = kind == i
                    here = pl[r][0].tolist()
                    local = tuple(
                        (here.index(a), here.index(b)) for a, b in before if a in here and b in here
                    )
                    if local not in W_ordered:
                        W_ordered[local] = shapley_weights(m, local)
                    phi[rows[r][:, None], pl[r]] = V[r] @ W_ordered[local]
                i, j = np.triu_indices(m, 1)
                pair = (pl[:, i] * k + pl[:, j]).ravel()
                pair_sums += np.bincount(pair, (V @ W_pairs).ravel(), k * k)

    combos, where = np.unique(np.concatenate([c for c, _ in asked]), return_inverse=True)
    evaluations = np.bincount(where, np.concatenate([count for _, count in asked])).astype(int)
    combos = np.unpackbits(combos.view(np.uint8).reshape(len(combos), -1), axis=1, count=k)
    return phi, base, pair_sums.reshape(k, k), sampled, combos.astype(bool), evaluations
