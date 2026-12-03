"""Extract voters' rankings of the political parties from scores/*.json.

Each simulation file has the shape

    {issue_question: {
        "parties": {party: {...}},                       # parties standing on this issue
        "ballots": {voter_id: {"district": str,
                               "ranking": [party, ...]}},  # best -> worst
        "rankings" / "scores" / "opinions" / ...          # not about parties
    }}

Only `ballots` contains the party rankings. (`rankings` and `scores` are voters
evaluating electoral systems such as fptp/stv, not parties.) The `*.judge.*`
and `*.compare.*` files contain no ballots and are skipped.

File names follow  {scenario}.{mode}[.p{N}].{model}.json, e.g.
    divisive-12.issue.mistral-medium-3.json
    divisive-12.issue.p635.llama-3.3-70b-instruct.json

Data quirks handled here:
  * On a few issues only 5 parties stand (no Green). Those ballots rank 5 parties.
  * Some LLM voters list a party twice (e.g. ["liberal", "liberal", ...]).
    Duplicates are dropped (first occurrence kept) and the ballot is flagged
    `valid=False`, so it can be filtered out.

Usage (from the repository root):
    python analysis/polarization/party_rankings.py                 # summary over all files
    python analysis/polarization/party_rankings.py --valid-only    # drop malformed ballots

    from analysis.polarization.party_rankings import load_ballots, rank_positions
    df = load_ballots()                                   # reads <repo>/scores by default
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "scores"   # <repo>/scores

# Left-to-right ordering, used only for display.
PARTIES = ["left", "green", "social-democrat", "liberal", "conservative", "right-populist"]

FILENAME_RE = re.compile(
    r"^(?P<scenario>[^.]+)\.(?P<mode>issue|platform)(?:\.p(?P<population>\d+))?\.(?P<model>.+)\.json$"
)


def parse_filename(path: Path) -> dict | None:
    """Return scenario/mode/population/model for a ballot file, or None if not one."""
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    meta = m.groupdict()
    meta["population"] = int(meta["population"]) if meta["population"] else None
    return meta


def _dedupe(ranking: list[str]) -> list[str]:
    seen: set[str] = set()
    return [p for p in ranking if not (p in seen or seen.add(p))]


def load_file(path: Path) -> pd.DataFrame:
    """One row per (issue, voter) ballot from a single simulation file."""
    meta = parse_filename(path)
    if meta is None:
        raise ValueError(f"Not a ballot file: {path.name}")
    with open(path) as f:
        data = json.load(f)
    if meta["population"] is None:  # no .pN tag: count the voters
        meta["population"] = len({v for sim in data.values() for v in sim["ballots"]})

    rows = []
    for issue, sim in data.items():
        candidates = set(sim["parties"])
        for voter, ballot in sim["ballots"].items():
            raw = ballot["ranking"]
            ranking = _dedupe(raw)
            rows.append(
                {
                    "file": path.name,
                    **meta,
                    "issue": issue,
                    "voter": voter,
                    "district": ballot.get("district"),
                    "n_candidates": len(candidates),
                    "ranking": tuple(ranking),
                    "raw_ranking": tuple(raw),
                    "valid": len(raw) == len(ranking) and set(ranking) == candidates,
                }
            )
    return pd.DataFrame(rows)


def load_ballots(data_dir: Path = DATA_DIR, pattern: str = "*.json") -> pd.DataFrame:
    """Load ballots from every matching ballot file in `data_dir`."""
    paths = sorted(p for p in data_dir.glob(pattern) if parse_filename(p))
    if not paths:
        raise FileNotFoundError(f"No ballot files matching {pattern!r} in {data_dir}")
    return pd.concat([load_file(p) for p in paths], ignore_index=True)


RUN_KEYS = ["scenario", "mode", "population", "model"]


def fixed_ranking_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Runs (scenario/mode/population/model) where every voter casts the same
    ranking on every issue, e.g. most `platform` runs."""
    n = df.groupby(RUN_KEYS + ["voter"])["ranking"].nunique()
    fixed = n.groupby(RUN_KEYS).max().eq(1)
    return fixed[fixed].index.to_frame(index=False)


def voter_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse runs with fixed per-voter rankings to one ballot per voter.

    Keeps only runs returned by `fixed_ranking_runs`; the result has one row per
    (run, voter) with columns RUN_KEYS + voter, district, ranking, valid.
    """
    runs = fixed_ranking_runs(df)
    sub = df.merge(runs, on=RUN_KEYS)
    return (
        sub.groupby(RUN_KEYS + ["voter"], as_index=False)
        .agg(district=("district", "first"), ranking=("ranking", "first"), valid=("valid", "all"))
    )


def rank_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Wide table: position (1 = top) of each party on each ballot; NaN if unranked."""
    pos = pd.DataFrame(
        [{p: i + 1 for i, p in enumerate(r)} for r in df["ranking"]],
        index=df.index,
    )
    return pos.reindex(columns=PARTIES)


# ---------------------------------------------------------------- left-right axis


def axis_positions(parties, axis: list[str] = PARTIES) -> dict[str, float]:
    """Position of each standing party on ``axis``, evenly spaced in [-1, 1] (left = -1).

    Parties not standing are skipped, so with 5 parties the ends are still -1 and 1.
    """
    standing = [p for p in axis if p in set(parties)]
    if missing := set(parties) - set(standing):
        raise ValueError(f"parties not on the axis: {sorted(missing)}")
    k = len(standing)
    return {p: (2 * i - (k - 1)) / (k - 1) for i, p in enumerate(standing)}


def is_single_peaked(ranking, axis: list[str] = PARTIES) -> bool:
    """True iff every prefix of ``ranking`` is a contiguous interval of ``axis``."""
    order = [p for p in axis if p in set(ranking)]
    idx = {p: i for i, p in enumerate(order)}
    lo = hi = idx[ranking[0]]
    for p in ranking[1:]:
        if idx[p] == lo - 1:
            lo -= 1
        elif idx[p] == hi + 1:
            hi += 1
        else:
            return False
    return True


def ranking_extremity(rankings, axis: list[str] = PARTIES) -> dict:
    """Extremity of an electorate, read off each voter's first choice on the left-right axis.

    Unlike agreement / polarization / diversity, which only compare the votes to
    each other, this needs an external axis: an electorate packed at the far
    right has agreement 1 but extremity 1.

        mean_position   mean position of the first choices, -1 (left) .. 1 (right)
        extremity       mean |position| of the first choices, 0 .. 1 (with 6 parties
                        the two centre parties sit at +-0.2, so the floor is 0.2)
        end_share       share of first choices for a party at either end of the axis
        single_peaked   share of ballots single-peaked on the axis (random: 2^(m-1) / m!),
                        i.e. how well the axis describes these voters at all
    """
    rankings = [tuple(r) for r in rankings]
    pos = axis_positions(rankings[0], axis)
    top = [pos[r[0]] for r in rankings]
    return {
        "mean_position": sum(top) / len(top),
        "extremity": sum(abs(t) for t in top) / len(top),
        "end_share": sum(abs(t) == 1 for t in top) / len(top),
        "single_peaked": sum(is_single_peaked(r, axis) for r in rankings) / len(rankings),
    }


# ---------------------------------------------------------------- summaries


def mean_rank(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Average position of each party (lower = preferred)."""
    pos = rank_positions(df)
    if not by:
        return pos.mean().to_frame("mean_rank").T
    return pos.join(df[by]).groupby(by).mean()


def first_place_share(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Share of ballots ranking each party first."""
    first = df["ranking"].str[0]
    if not by:
        return first.value_counts(normalize=True).reindex(PARTIES).fillna(0).to_frame("share").T
    return (
        pd.crosstab([df[c] for c in by], first, normalize="index")
        .reindex(columns=PARTIES)
        .fillna(0)
    )


def pairwise_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """M[a, b] = share of ballots (ranking both) that put a above b."""
    pos = rank_positions(df)
    m = pd.DataFrame(index=PARTIES, columns=PARTIES, dtype=float)
    for a in PARTIES:
        for b in PARTIES:
            if a == b:
                continue
            both = pos[a].notna() & pos[b].notna()
            m.loc[a, b] = (pos.loc[both, a] < pos.loc[both, b]).mean()
    return m


def top_rankings(df: pd.DataFrame, k: int = 10) -> pd.Series:
    """Most frequent full rankings."""
    counts = Counter(" > ".join(r) for r in df["ranking"])
    return pd.Series(dict(counts.most_common(k)), name="count")


# ---------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--pattern", default="*.json", help="glob for files, e.g. 'divisive-12.issue.*'")
    ap.add_argument("--valid-only", action="store_true", help="drop malformed ballots")
    ap.add_argument("--out", type=Path, help="write the ballot table to this CSV")
    args = ap.parse_args()

    df = load_ballots(args.data_dir, args.pattern)
    n_bad = (~df["valid"]).sum()
    print(f"Loaded {len(df):,} ballots from {df['file'].nunique()} files "
          f"({n_bad} malformed{', dropped' if args.valid_only else ''}).")
    if args.valid_only:
        df = df[df["valid"]]

    pd.set_option("display.width", 200, "display.max_columns", 20,
                  "display.float_format", "{:.2f}".format)

    print("\n=== Mean rank (1 = top), overall ===")
    print(mean_rank(df).to_string())
    print("\n=== Mean rank by scenario / mode / model ===")
    print(mean_rank(df, ["scenario", "mode", "population", "model"]).to_string())
    print("\n=== First-place share by scenario / mode / model ===")
    print(first_place_share(df, ["scenario", "mode", "population", "model"]).to_string())
    print("\n=== Pairwise: share ranking ROW above COLUMN ===")
    print(pairwise_matrix(df).to_string())
    print("\n=== Most common rankings ===")
    print(top_rankings(df).to_string())

    if args.out:
        out = df.assign(ranking=df["ranking"].map(" > ".join),
                        raw_ranking=df["raw_ranking"].map(" > ".join))
        out = out.join(rank_positions(df).add_prefix("pos_"))
        out.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
