r"""sw-cntr^V agreement, polarization and diversity, ported from the morda project.

For an election E = (C, V) with n voters and m candidates,

    sw-cntr^V-agr(E) = 1 - sw-score^V(E) / N_cntr(m, n, sw, V)

    sw-score^V(E)    = min_{u in V} sum_{v in V} swap(u, v)
                       the total swap (Kendall tau) distance from the best
                       "dictator" drawn from the electorate to all the votes
    N_cntr(m, n)     = n * m(m-1)/4
                       the same score on the uniformity election UN(m),
                       scaled to n voters

So an identity election scores 1, and one where the voters disagree as much as
they can scores 0.  Same code path as morda: `morda.scores.central_object`
(level "V", metric "swap") and `morda.indices.normalization`.

Votes use morda's representation: an (n, m) int array, one vote per row,
candidate ids from most to least preferred.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence

import numpy as np

_CHUNK = 4096


def positions(votes: np.ndarray) -> np.ndarray:
    """``positions[i, a] == k`` iff voter ``i`` ranks candidate ``a`` at place ``k``."""
    votes = np.atleast_2d(np.asarray(votes))
    n, m = votes.shape
    pos = np.empty((n, m), dtype=np.int64)
    np.put_along_axis(pos, votes, np.arange(m), axis=1)
    return pos


def pairwise_wins(votes: np.ndarray) -> np.ndarray:
    """``(m, m)`` int array with ``wins[a, b] = |V^{a > b}|``."""
    pos = positions(votes)
    n, m = pos.shape
    wins = np.zeros((m, m), dtype=np.int64)
    for start in range(0, n, _CHUNK):
        p = pos[start:start + _CHUNK]
        wins += (p[:, :, None] < p[:, None, :]).sum(axis=0)
    return wins


def _type_totals_swap(types: np.ndarray, wins: np.ndarray) -> np.ndarray:
    """``sum_v swap(u, v)`` for each distinct vote ``u`` in ``types``.

    A vote ``u`` disagrees with ``wins[b, a]`` voters on each pair it ranks
    ``a`` above ``b``, so all types are scored at once from the win matrix.
    """
    pos = positions(types)                                    # (t, m)
    above = pos[:, :, None] < pos[:, None, :]                 # (t, a, b): u ranks a above b
    return np.einsum("tab,ba->t", above.astype(float), wins.astype(float))


def sw_cntr_v_center(votes: np.ndarray) -> tuple[np.ndarray, float]:
    """``(u*, sw-score^V)``: the vote of the election closest to all others, and its score."""
    votes = _check(votes)
    types = np.unique(votes, axis=0)
    totals = _type_totals_swap(types, pairwise_wins(votes))
    best = int(np.argmin(totals))
    return types[best], float(totals[best])


def sw_cntr_v_agreement(votes: np.ndarray) -> float:
    """``sw-cntr^V-agr(E) = 1 - sw-score^V(E) / (n m (m-1) / 4)``."""
    votes = _check(votes)
    n, m = votes.shape
    _, score = sw_cntr_v_center(votes)
    return 1.0 - score / (n * m * (m - 1) / 4)


def swap_distance_matrix(types: np.ndarray) -> np.ndarray:
    """``(t, t)`` swap (Kendall tau) distances between the given votes."""
    pos = positions(types)
    a, b = np.triu_indices(pos.shape[1], k=1)
    above = pos[:, a] < pos[:, b]                             # (t, pairs)
    return (above[:, None, :] != above[None, :, :]).sum(axis=2).astype(float)


def sw_cntr_v_polarization(votes: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    r"""``(pol, medoids, mask)`` for ``sw-cntr^V-pol``, as morda's ``method="medoid"``.

        sw-cntr^V-pol(E) = max_{V1, V2} sum_i |V_i|/n * agr(V_i)  -  agr(E)

    For a -cntr-V index the sizes cancel, so the best split is the 2-medoids
    clustering with medoids restricted to the votes cast:

        sum_i |V_i|/n * agr(V_i) = 1 - min_{u1, u2} sum_v min_i swap(u_i, v) / (n sigma)

    with sigma = m(m-1)/4.  Enumerating all pairs of distinct votes is exact.
    The trivial split is admitted (morda's ``allow_empty=True``), so pol >= 0.

    ``medoids`` is a ``(2, m)`` array of the two camp centers (or ``(1, m)``
    when no split helps); ``mask`` is True for voters nearest the first.
    """
    votes = _check(votes)
    values, chosen, types, dist = medoid_partition_values(votes, kmax=2)
    pol = values[1] - values[0]
    if pol <= 0:                                              # no split beats the whole
        return 0.0, types[list(chosen[0])], np.ones(len(votes), dtype=bool)
    a, b = chosen[1]
    row = {tuple(t): r for r, t in enumerate(types)}
    rows = np.array([row[tuple(v)] for v in votes])
    mask = dist[a, rows] <= dist[b, rows]                     # ties to the first, as morda
    return float(pol), types[[a, b]], mask


DIVERSITY_PARTS = 5


def sw_cntr_v_diversity(votes: np.ndarray, parts: int = DIVERSITY_PARTS) -> tuple[float, list[float]]:
    r"""``(div, [W_1..W_parts])`` for ``sw-cntr^V-div``, as morda's ``method="medoid"``.

        sw-cntr^V-div(E) = 1 - (1/5) sum_{k=1}^{5} W_k,
        W_k = max over partitions into at most k parts of sum_i |V_i|/n agr(V_i)
            = 1 - (best k-medoids cost over the votes cast) / (n sigma)

    0 on an identity election; low when voters fall into a few cohesive camps
    (an antagonism election is polarized, not diverse); high when they
    disagree in no particular pattern.
    """
    votes = _check(votes)
    values, *_ = medoid_partition_values(votes, kmax=parts)
    return float(1.0 - sum(values) / len(values)), values


def _best_medoids(dist: np.ndarray, weights: np.ndarray, k: int) -> tuple[float, tuple]:
    """Exact cheapest set of ``k`` medoids: ``min_S sum_j w_j min_{i in S} d(i, j)``.

    Enumerates every set like morda's ``_best_medoids``, but in a cheaper order:
    the first ``k - 2`` medoids are looped over in Python and, for each such
    prefix, every choice of the last two is scored in one vectorized product.
    """
    t = len(weights)
    if k == 1:
        cost = dist @ weights
        i = int(cost.argmin())
        return float(cost[i]), (i,)
    I, J = np.triu_indices(t, k=1)                            # pairs, sorted by I
    pair_min = np.minimum(dist[I], dist[J])                   # (pairs, t)
    first = np.searchsorted(I, np.arange(t + 1))              # pairs with I >= c start here
    best, arg = np.inf, None
    for prefix in itertools.combinations(range(t), k - 2):
        start = first[prefix[-1] + 1] if prefix else 0
        if start >= len(I):
            continue
        block = pair_min[start:]
        if prefix:
            block = np.minimum(block, dist[list(prefix)].min(axis=0))
        cost = block @ weights
        p = int(cost.argmin())
        if cost[p] < best:
            best, arg = float(cost[p]), prefix + (int(I[start + p]), int(J[start + p]))
    return best, arg


def medoid_partition_values(votes: np.ndarray, kmax: int):
    """``(values, chosen, types, dist)``: ``W_1..W_kmax`` and the medoids attaining each.

    Mirrors ``morda.partitions.medoid_partition_values`` with ``allow_empty=True``:
    the sequence is the best over *at most* ``k`` parts, hence non-decreasing.
    """
    n, m = votes.shape
    sigma = m * (m - 1) / 4
    types, counts = np.unique(votes, axis=0, return_counts=True)
    dist = swap_distance_matrix(types)
    weights = counts.astype(float)

    values, chosen, running, best_set = [], [], -np.inf, None
    for k in range(1, kmax + 1):
        cost, argbest = _best_medoids(dist, weights, min(k, len(types)))
        value = 1.0 - cost / (n * sigma)
        if value <= running:
            values.append(running)
            chosen.append(best_set)
        else:
            running, best_set = value, argbest
            values.append(value)
            chosen.append(argbest)
    return values, chosen, types, dist


def _check(votes) -> np.ndarray:
    votes = np.asarray(votes)
    if votes.ndim != 2 or not np.issubdtype(votes.dtype, np.integer):
        raise ValueError("expected an (n, m) integer array of votes")
    n, m = votes.shape
    if n == 0:
        raise ValueError("an election needs at least one vote")
    if m < 2:
        raise ValueError("the index needs at least two candidates")
    if not (np.sort(votes, axis=1) == np.arange(m)).all():
        raise ValueError("every vote must be a permutation of 0..m-1")
    return votes


# ---------------------------------------------------------------- party ballots


def to_election(rankings: Iterable[Sequence[str]],
                candidates: Sequence[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Turn party rankings (tuples of names) into morda's ``(n, m)`` int array.

    ``candidates`` fixes the id of each party (default: sorted names found).
    Every ranking must be a complete order over the same candidates.
    """
    rankings = [tuple(r) for r in rankings]
    if candidates is None:
        candidates = sorted({p for r in rankings for p in r})
    idx = {c: i for i, c in enumerate(candidates)}
    m = len(candidates)
    bad = [r for r in rankings if len(r) != m or set(r) != set(candidates)]
    if bad:
        raise ValueError(f"{len(bad)} rankings are not complete orders over {list(candidates)}, "
                         f"e.g. {bad[0]}")
    return np.array([[idx[p] for p in r] for r in rankings], dtype=np.int64), list(candidates)


def ranking_agreement(rankings: Iterable[Sequence[str]]) -> dict:
    """sw-cntr^V agreement of a set of party rankings, plus the central vote."""
    votes, candidates = to_election(rankings)
    center, score = sw_cntr_v_center(votes)
    n, m = votes.shape
    return {
        "n": n,
        "m": m,
        "distinct_votes": len(np.unique(votes, axis=0)),
        "sw_cntr_v_agr": 1.0 - score / (n * m * (m - 1) / 4),
        "center": " > ".join(candidates[c] for c in center),
    }


def ranking_polarization(rankings: Iterable[Sequence[str]], with_mask: bool = False):
    """sw-cntr^V polarization of a set of party rankings, with the two camps.

    Besides the index, describes the best split:
        camp_balance     smaller camp / n, in [0, 1/2]; a 90/10 split is barely a split
        camp_separation  swap distance between the camp centers / (m choose 2), in [0, 1];
                         1 when the centers are reverse orders
    Both are 0 when no split beats the whole electorate.  With ``with_mask``
    also returns the boolean camp of each ranking (True = camp 1), in input order.
    """
    votes, candidates = to_election(rankings)
    n, m = votes.shape
    pol, medoids, mask = sw_cntr_v_polarization(votes)
    name = lambda v: " > ".join(candidates[c] for c in v)
    out = {"sw_cntr_v_pol": pol,
           "camp1_center": name(medoids[0]), "camp1_size": int(mask.sum())}
    if len(medoids) > 1:
        out.update(camp2_center=name(medoids[1]), camp2_size=int((~mask).sum()))
        out["camp_balance"] = float(min(mask.sum(), (~mask).sum()) / n)
        out["camp_separation"] = float(swap_distance_matrix(medoids)[0, 1] / (m * (m - 1) / 2))
    else:
        out.update(camp_balance=0.0, camp_separation=0.0)
    return (out, mask) if with_mask else out


def ranking_diversity(rankings: Iterable[Sequence[str]], parts: int = DIVERSITY_PARTS) -> dict:
    """sw-cntr^V diversity of a set of party rankings, with W_1..W_parts."""
    votes, _ = to_election(rankings)
    div, values = sw_cntr_v_diversity(votes, parts)
    return {"sw_cntr_v_div": div, **{f"W{k}": v for k, v in enumerate(values, 1)}}
