"""sw-cntr^V agreement, polarization and diversity of the simulated party ballots.

Modules
    agreement        the indices themselves, on (n, m) integer vote arrays
    party_rankings   load the party ballots from scores/*.json
    compute_indices  one row of indices per election instance -> results/indices.csv
    plot_indices     figures from results/indices.csv -> plots/

Each module runs either as a script or as part of this package, from any
working directory:

    python analysis/polarization/compute_indices.py
    python -m analysis.polarization.compute_indices
"""
