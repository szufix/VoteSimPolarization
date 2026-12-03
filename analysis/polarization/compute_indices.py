"""Polarization measures for every election instance, and issue alignment across instances.

An instance is one issue in one file (scenario/mode/population/model): the
ballots of all voters on that issue.  Malformed ballots (a party listed twice)
are dropped; on issues where only 5 parties stand, the election has m = 5.

Outputs
    indices.csv     one row per instance:
                      sw-cntr^V agreement, polarization (bimodality), diversity, W1..W5;
                      the two camps, their balance and separation (agreement.py);
                      extremity on the left-right axis (party_rankings.ranking_extremity)
    alignment.csv   one row per run and pair of issues: issue constraint and
                    alignment of the camps (alignment.py)

Usage (from the repository root):
    python analysis/polarization/compute_indices.py                     # all files -> analysis/polarization/results/
    python analysis/polarization/compute_indices.py --pattern 'harm-12.*' --out analysis/polarization/results/harm.csv
    python -m analysis.polarization.compute_indices                     # same, run as a module
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

if __package__:  # python -m analysis.polarization.compute_indices, or imported from the package
    from .agreement import ranking_agreement, ranking_diversity, ranking_polarization
    from .alignment import issue_alignment
    from .party_rankings import DATA_DIR, RUN_KEYS, load_ballots, ranking_extremity
else:            # python analysis/polarization/compute_indices.py
    from agreement import ranking_agreement, ranking_diversity, ranking_polarization
    from alignment import issue_alignment
    from party_rankings import DATA_DIR, RUN_KEYS, load_ballots, ranking_extremity

INSTANCE_KEYS = RUN_KEYS + ["issue"]
OUT = Path(__file__).resolve().parent / "results" / "indices.csv"


def _indices(item):
    key, voters, rankings, dropped = item
    t0 = time.time()
    row = dict(zip(INSTANCE_KEYS, key))
    row["dropped"] = dropped
    row.update(ranking_agreement(rankings))
    pol, mask = ranking_polarization(rankings, with_mask=True)
    row.update(pol)
    row.update(ranking_diversity(rankings))
    row.update(ranking_extremity(rankings))
    row["seconds"] = time.time() - t0
    camps = {"voter": voters, "camp": [1 if c else 2 for c in mask]}
    return row, camps


def compute(df: pd.DataFrame, workers: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(indices, camps)``: one row per instance, and the camp (1 or 2) of every valid ballot."""
    items = [
        (key, list(v.loc[:, "voter"]), list(v.loc[:, "ranking"]), int((~g["valid"]).sum()))
        for key, g in df.groupby(INSTANCE_KEYS, sort=False)
        for v in [g[g["valid"]]]
    ]
    # biggest elections first so the pool stays busy
    items.sort(key=lambda it: -len(set(it[2])))
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        results = list(pool.map(_indices, items))
    indices = pd.DataFrame([row for row, _ in results]).sort_values(INSTANCE_KEYS, ignore_index=True)
    camps = pd.concat(
        [pd.DataFrame(c).assign(**dict(zip(INSTANCE_KEYS, item[0])))
         for item, (_, c) in zip(items, results)],
        ignore_index=True,
    )[INSTANCE_KEYS + ["voter", "camp"]]
    return indices, camps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--pattern", default="*.json")
    ap.add_argument("--out", type=Path, default=OUT, help="per-instance indices (default: %(default)s)")
    ap.add_argument("--alignment-out", type=Path,
                    help="per issue-pair alignment (default: alignment.csv next to --out)")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    alignment_out = args.alignment_out or args.out.with_name(
        "alignment.csv" if args.out.name == "indices.csv" else f"{args.out.stem}_alignment.csv")

    df = load_ballots(args.data_dir, args.pattern)
    t0 = time.time()
    res, camps = compute(df, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"{len(res)} instances in {time.time() - t0:.0f}s -> {args.out}")

    al = issue_alignment(df, camps, RUN_KEYS)
    alignment_out.parent.mkdir(parents=True, exist_ok=True)
    al.to_csv(alignment_out, index=False)
    print(f"{len(al)} issue pairs -> {alignment_out}")

    pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
    summary = res.groupby(RUN_KEYS)[["sw_cntr_v_agr", "sw_cntr_v_pol", "sw_cntr_v_div",
                                     "camp_balance", "camp_separation",
                                     "extremity", "end_share", "single_peaked"]].mean()
    summary = summary.join(al.groupby(RUN_KEYS)[["constraint", "alignment"]].mean())
    print(summary.to_string())


if __name__ == "__main__":
    main()
