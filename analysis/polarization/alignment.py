r"""Issue constraint and issue alignment: do the same voters split the same way across issues?

In issue mode every voter casts one ballot per issue, so each pair of issues
(A, B) in a run can be compared on the voters who cast a valid ballot on both:

    constraint   mean over voters of the Kendall tau between the voter's ranking
                 on A and on B (over the parties standing on both), in [-1, 1].
                 1 = every voter ranks the parties the same way on every issue.
    alignment    adjusted Rand index between the two sw-cntr^V camps on A and the
                 two camps on B, in about [-1/2, 1].  1 = the same voters are on
                 the same side on both issues (one society-wide cleavage); 0 = the
                 splits are unrelated (cross-cutting cleavages).  NaN when either
                 issue has no split (polarization 0).

Platform runs where voters cast the same ballot on every issue score 1 on both
by construction; the measures are meant for issue mode.
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pandas as pd


def kendall_tau(r1, r2) -> float:
    """Kendall tau between two rankings, over the candidates both of them rank."""
    pos2 = {p: i for i, p in enumerate(r2)}
    common = [p for p in r1 if p in pos2]                     # in r1's order
    pairs = list(itertools.combinations(common, 2))
    if not pairs:
        return float("nan")
    concordant = sum(pos2[a] < pos2[b] for a, b in pairs)
    return (2 * concordant - len(pairs)) / len(pairs)


def adjusted_rand(a, b) -> float:
    """Adjusted Rand index of two labelings of the same items (NaN if either is trivial)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return float("nan")
    table = pd.crosstab(a, b).to_numpy()
    same_both = sum(comb(int(x), 2) for x in table.ravel())
    same_a = sum(comb(int(x), 2) for x in table.sum(axis=1))
    same_b = sum(comb(int(x), 2) for x in table.sum(axis=0))
    expected = same_a * same_b / comb(len(a), 2)
    best = (same_a + same_b) / 2
    return (same_both - expected) / (best - expected)


def issue_alignment(ballots: pd.DataFrame, camps: pd.DataFrame, run_keys: list[str]) -> pd.DataFrame:
    """One row per (run, issue A, issue B) with constraint, alignment and voter counts.

    ``ballots``: output of ``party_rankings.load_ballots`` (only valid ballots are used).
    ``camps``: ``run_keys + [issue, voter, camp]`` as produced by ``compute_indices.compute``.
    """
    valid = ballots[ballots["valid"]]
    camps_by_run = dict(list(camps.groupby(run_keys, sort=False)))
    rows = []
    for run, g in valid.groupby(run_keys, sort=False):
        R = g.pivot(index="voter", columns="issue", values="ranking")
        C = camps_by_run[run].pivot(index="voter", columns="issue", values="camp")
        for a, b in itertools.combinations(sorted(R.columns), 2):
            both = R[[a, b]].dropna()
            taus = [kendall_tau(x, y) for x, y in zip(both[a], both[b])]
            cab = C[[a, b]].dropna()
            rows.append({
                **dict(zip(run_keys, run)), "issue_a": a, "issue_b": b,
                "n_voters": len(both),
                "constraint": float(np.nanmean(taus)) if taus else float("nan"),
                "alignment": adjusted_rand(cab[a], cab[b]),
            })
    return pd.DataFrame(rows)
