"""Polarization of the simulated party ballots, measured from voters' rankings.

Four notions, kept apart:
    dispersion / diversity  sw-cntr^V agreement and diversity             (agreement.py)
    bimodality              sw-cntr^V polarization, camp balance/separation (agreement.py)
    extremity               first choices on the left-right party axis     (party_rankings.py)
    issue alignment         constraint and camp alignment across issues    (alignment.py)
(Affective polarization needs per-party ratings, which the ballots do not have.)

Modules
    agreement        sw-cntr^V indices on (n, m) integer vote arrays
    party_rankings   load the party ballots from scores/*.json; left-right axis measures
    alignment        issue constraint and alignment between pairs of issues
    compute_indices  all of the above -> results/indices.csv and results/alignment.csv
    plot_indices     figures from results/indices.csv -> plots/

Each module runs either as a script or as part of this package, from any
working directory:

    python analysis/polarization/compute_indices.py
    python -m analysis.polarization.compute_indices
"""
