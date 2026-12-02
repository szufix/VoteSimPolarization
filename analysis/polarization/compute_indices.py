"""sw-cntr^V agreement, polarization and diversity for every election instance.

An instance is one issue in one file (scenario/mode/population/model): the
ballots of all voters on that issue.  Malformed ballots (a party listed twice)
are dropped; on issues where only 5 parties stand, the election has m = 5.

Usage (from the repository root):
    python analysis/polarization/compute_indices.py                     # all files -> analysis/polarization/results/indices.csv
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
    from .party_rankings import DATA_DIR, RUN_KEYS, load_ballots
else:            # python analysis/polarization/compute_indices.py
    from agreement import ranking_agreement, ranking_diversity, ranking_polarization
    from party_rankings import DATA_DIR, RUN_KEYS, load_ballots

INSTANCE_KEYS = RUN_KEYS + ["issue"]
OUT = Path(__file__).resolve().parent / "results" / "indices.csv"


def _indices(item):
    key, rankings, dropped = item
    t0 = time.time()
    row = dict(zip(INSTANCE_KEYS, key))
    row["dropped"] = dropped
    row.update(ranking_agreement(rankings))
    row.update(ranking_polarization(rankings))
    row.update(ranking_diversity(rankings))
    row["seconds"] = time.time() - t0
    return row


def compute(df: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """One row per instance with agr, pol, div, W1..W5 and the two camps."""
    items = [
        (key, list(g.loc[g["valid"], "ranking"]), int((~g["valid"]).sum()))
        for key, g in df.groupby(INSTANCE_KEYS, sort=False)
    ]
    # biggest elections first so the pool stays busy
    items.sort(key=lambda it: -len(set(it[1])))
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        rows = list(pool.map(_indices, items))
    return pd.DataFrame(rows).sort_values(INSTANCE_KEYS, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--pattern", default="*.json")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()

    df = load_ballots(args.data_dir, args.pattern)
    t0 = time.time()
    res = compute(df, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"{len(res)} instances in {time.time() - t0:.0f}s -> {args.out}")

    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    summary = res.groupby(RUN_KEYS)[["distinct_votes", "sw_cntr_v_agr", "sw_cntr_v_pol",
                                     "sw_cntr_v_div"]].mean()
    print(summary.to_string())


if __name__ == "__main__":
    main()
