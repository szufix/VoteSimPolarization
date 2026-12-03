"""Figures for sw-cntr^V agreement / polarization / diversity (results/indices.csv).

Run compute_indices.py first, then, from the repository root:

    python analysis/polarization/plot_indices.py        # -> analysis/polarization/plots/*.png and *.pdf
    python analysis/polarization/plot_indices.py --indices other.csv --out-dir somewhere/

Figures
    issues.*        per-issue dot plot: every reliable model (small dots) and their
                    mean (large dot), for agreement, polarization and diversity
    heatmap.*       polarization of every divisive-12 issue election, issue x model
    map_pol.*       agreement vs polarization, one panel per model
    map_div.*       agreement vs diversity, one panel per model
    measures.*      bimodality, extremity and issue-alignment measures, one row per model
    alignment.*     issue x issue alignment of the camps (needs results/alignment.csv)

The grey cloud / band marked "random" is impartial culture (n=120, m=6).  The
agreement / polarization / diversity baseline is computed once and cached in
results/ic_baseline.csv; the cheaper camp, axis and alignment baseline is
recomputed from the same random elections on every run.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.cm
import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

if __package__:  # python -m analysis.polarization.plot_indices, or imported from the package
    from .agreement import (ranking_polarization, sw_cntr_v_agreement, sw_cntr_v_diversity,
                            sw_cntr_v_polarization)
    from .alignment import adjusted_rand, kendall_tau
    from .party_rankings import PARTIES, ranking_extremity
else:            # python analysis/polarization/plot_indices.py
    from agreement import (ranking_polarization, sw_cntr_v_agreement, sw_cntr_v_diversity,
                           sw_cntr_v_polarization)
    from alignment import adjusted_rand, kendall_tau
    from party_rankings import PARTIES, ranking_extremity

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGS = ROOT / "plots"

# ---------------------------------------------------------------- style
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # validated all-pairs
RANDOM = "#c3c2b7"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

SHORT = {
    "gemini-2.5-flash-lite": "gemini-2.5-flash-lite", "gemma-4-31b-it": "gemma-4-31b",
    "grok-4.1-fast": "grok-4.1-fast", "llama-3.3-70b-instruct": "llama-3.3-70b",
    "mistral-medium-3": "mistral-medium-3", "mistral-small-3.1-24b-instruct": "mistral-small-3.1",
    "gemma-4-26b-a4b-it": "gemma-4-26b", "hermes-3-llama-3.1-70b": "hermes-3-70b",
    "llama-3.1-8b-instruct": "llama-3.1-8b",
}
RELIABLE = list(SHORT)[:6]
UNRELIABLE = list(SHORT)[6:]

ISSUES = {
    "Under what": "Death penalty", "How should firearms": "Firearms",
    "Should there be a universal": "Universal basic income", "How should athletic": "Trans athletes",
    "Should there be mandatory": "National service", "How should healthcare": "Healthcare",
    "Should affirmative": "Affirmative action", "How should abortion": "Abortion",
    "Should immigration": "Immigration", "How should law enforcement": "Law enforcement",
    "Should fossil fuel companies": "Fossil fuel liability", "When, if ever": "Religious exemptions",
    "Should governments implement social credit": "Social credit scoring",
    "Should fossil fuel extraction": "Fossil fuel extraction ban", "What surveillance": "Police surveillance",
    "Should water": "Water privatization", "Should genetic": "Embryo editing",
    "What is the right policy regarding autonomous": "Autonomous AI",
    "How should border": "Border security", "How should vaccination": "Vaccination policy",
    "Should law enforcement use facial": "Facial recognition", "Should hate speech": "Hate speech",
    "Should social media": "Social media liability", "How should we approach pharma": "Pharma companies",
}
INDICES = [("sw_cntr_v_agr", "Agreement"), ("sw_cntr_v_pol", "Polarization"),
           ("sw_cntr_v_div", "Diversity")]


def issue_label(q: str) -> str:
    return next((v for k, v in ISSUES.items() if q.startswith(k)), q[:30])


def save(fig, name: str, figs: Path = FIGS) -> None:
    figs.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", figs / f"{name}.png")


# ---------------------------------------------------------------- random baseline
def _ic_votes(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(6) for _ in range(120)])


def _ic(seed: int) -> dict:
    votes = _ic_votes(seed)
    return {"sw_cntr_v_agr": sw_cntr_v_agreement(votes),
            "sw_cntr_v_pol": sw_cntr_v_polarization(votes)[0],
            "sw_cntr_v_div": sw_cntr_v_diversity(votes)[0]}


def ic_baseline(samples: int = 64, path: Path = RESULTS / "ic_baseline.csv") -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    print(f"computing impartial-culture baseline ({samples} elections)...")
    with ProcessPoolExecutor() as pool:
        ic = pd.DataFrame(list(pool.map(_ic, range(samples))))
    path.parent.mkdir(parents=True, exist_ok=True)
    ic.to_csv(path, index=False)
    return ic


def ic_measures(samples: int = 64) -> pd.DataFrame:
    """Camp, axis and alignment measures on the same random elections as ``ic_baseline``.

    For constraint / alignment, elections ``s`` and ``s + 1`` play two issues
    voted on by the same 120 voters.
    """
    rows, prev = [], None
    for seed in range(samples + 1):
        rankings = [tuple(PARTIES[c] for c in v) for v in _ic_votes(seed)]
        pol, mask = ranking_polarization(rankings, with_mask=True)
        if prev is not None:
            prev_rankings, prev_mask, row = prev
            row["constraint"] = float(np.mean([kendall_tau(a, b) for a, b in zip(prev_rankings, rankings)]))
            row["alignment"] = adjusted_rand(prev_mask, mask)
            rows.append(row)
        row = {k: pol[k] for k in ("camp_balance", "camp_separation")}
        row.update(ranking_extremity(rankings))
        prev = rankings, mask, row
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- data
def load(path: Path = RESULTS / "indices.csv") -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run compute_indices.py first")
    r = pd.read_csv(path)
    r["Issue"] = r["issue"].map(issue_label)
    r["Model"] = r["model"].map(SHORT)
    return r


def distinct_platform(r: pd.DataFrame) -> pd.DataFrame:
    """Platform elections repeat across issues; keep each distinct one once."""
    p = r[r["mode"] == "platform"]
    return p.drop_duplicates(["model", "sw_cntr_v_agr", "sw_cntr_v_pol", "sw_cntr_v_div"])


# ---------------------------------------------------------------- figures
def fig_issues(r: pd.DataFrame, ic: pd.DataFrame, figs: Path = FIGS) -> None:
    s = r[(r["mode"] == "issue") & (r["population"] == 120) & r["model"].isin(RELIABLE)]
    n_models = s.groupby("scenario")["model"].nunique()
    order = (s.groupby(["scenario", "Issue"])["sw_cntr_v_pol"].mean()
               .reset_index().sort_values(["scenario", "sw_cntr_v_pol"], ascending=[False, True]))
    # harm block at the bottom, divisive on top; each sorted by mean polarization
    order = pd.concat([order[order.scenario == "harm-12"], order[order.scenario == "divisive-12"]])
    ypos = {(sc, i): k + (1.2 if sc == "divisive-12" else 0)
            for k, (sc, i) in enumerate(zip(order.scenario, order.Issue))}
    color = {"divisive-12": BLUE, "harm-12": AQUA}
    marker = {"divisive-12": "o", "harm-12": "^"}

    fig, axes = plt.subplots(1, 3, figsize=(10, 7.2), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (col, title) in zip(axes, INDICES):
        lo, hi = ic[col].quantile([0.025, 0.975])
        ax.axvspan(lo, hi, color=RANDOM, alpha=0.35, lw=0, zorder=0)
        ax.text((lo + hi) / 2, len(ypos) + 1.4, "random", ha="center", va="bottom",
                color=MUTED, fontsize=8)
        for (sc, issue), g in s.groupby(["scenario", "Issue"]):
            y = ypos[(sc, issue)]
            ax.plot([g[col].min(), g[col].max()], [y, y], color=color[sc], alpha=0.35, lw=1.2,
                    solid_capstyle="round", zorder=1)
            ax.scatter(g[col], np.full(len(g), y), s=12, color=color[sc], alpha=0.45,
                       marker=marker[sc], linewidths=0, zorder=2)
            ax.scatter(g[col].mean(), y, s=46, color=color[sc], marker=marker[sc],
                       edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.set_title(title, color=INK, loc="left", fontweight="semibold")
        ax.set_xlim(0, 0.75)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.8, len(ypos) + 2.2)
    axes[0].set_yticks(list(ypos.values()), [i for _, i in ypos])
    harm_rows = [y for (sc, _), y in ypos.items() if sc == "harm-12"]
    if harm_rows:                                             # rule between the two blocks
        for ax in axes:
            ax.axhline(max(harm_rows) + 0.6, color=AXIS, lw=0.8)
    handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, ms=7,
               label=f"divisive-12 (mean of {n_models.get('divisive-12', 0)} models)"),
        Line2D([], [], marker="^", ls="", color=AQUA, ms=7,
               label=f"harm-12 (mean of {n_models.get('harm-12', 0)} models)"),
        Line2D([], [], marker="o", ls="", color=MUTED, alpha=0.5, ms=4, label="single model"),
        mpl.patches.Patch(color=RANDOM, alpha=0.5, label="random voters, 95% range"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               labelcolor=INK2)
    fig.suptitle("sw-cntr-V indices per issue  ·  issue mode, 120 voters, reliable models",
                 x=0.125, ha="left", y=0.96, color=INK, fontsize=11, fontweight="semibold")
    save(fig, "issues", figs)


def fig_heatmap(r: pd.DataFrame, figs: Path = FIGS) -> None:
    d = r[(r["scenario"] == "divisive-12") & (r["mode"] == "issue")].copy()
    d["col"] = d["Model"] + np.where(d["population"] == 635, "\n(635 voters)", "")
    cols = ([SHORT[m] for m in RELIABLE] + [f"{SHORT[m]}\n(635 voters)" for m in
            ("llama-3.3-70b-instruct", "mistral-medium-3")] + [SHORT[m] for m in UNRELIABLE])
    P = d.pivot(index="Issue", columns="col", values="sw_cntr_v_pol")[cols]
    P = P.loc[P[[SHORT[m] for m in RELIABLE]].mean(axis=1).sort_values(ascending=False).index]

    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    gap = [0, 1, 2, 3, 4, 5, 6.25, 7.25, 8.5, 9.5, 10.5]          # gaps between the three groups
    vmin, vmax = 0.0, 0.7
    for j, c in enumerate(cols):
        for i, issue in enumerate(P.index):
            v = P.loc[issue, c]
            ax.add_patch(mpl.patches.Rectangle((gap[j] + 0.03, i + 0.03), 0.94, 0.94,
                                               color=cmap((v - vmin) / (vmax - vmin)), lw=0))
            light = (v - vmin) / (vmax - vmin) > 0.5
            ax.text(gap[j] + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if light else INK)
    ax.set_xlim(0, gap[-1] + 1)
    ax.set_ylim(len(P), 0)
    ax.set_xticks([g + 0.5 for g in gap], [c.replace("\n", " ") for c in cols], fontsize=8,
                  rotation=35, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(P)) + 0.5, P.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for x0, x1, lab in [(0, 6, "reliable models · 120 voters"), (6.25, 8.25, "635 voters"),
                        (8.5, 11.5, "unreliable models")]:
        ax.annotate("", (x0 + 0.05, len(P) + 0.45), (x1 - 0.05, len(P) + 0.45),
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=1), annotation_clip=False)
        ax.text((x0 + x1) / 2, len(P) + 0.75, lab, ha="center", va="top", color=MUTED, fontsize=8)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.015)
    cb.outline.set_visible(False)
    cb.set_label("sw-cntr-V polarization", color=INK2)
    ax.set_title("Polarization of every divisive-12 issue election (rows sorted by reliable-model mean)",
                 loc="left", color=INK, fontweight="semibold", pad=78, fontsize=11)
    save(fig, "heatmap", figs)


def fig_map(r: pd.DataFrame, ic: pd.DataFrame, ycol: str, ylabel: str, name: str,
            figs: Path = FIGS) -> None:
    models = RELIABLE + UNRELIABLE
    fig, axes = plt.subplots(3, 3, figsize=(10, 9.2), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.28, "wspace": 0.14})
    plat = distinct_platform(r)
    groups = [  # (filter, color, marker, size, label)
        (lambda g: g[(g["mode"] == "issue") & (g.scenario == "divisive-12") & (g.population == 120)],
         BLUE, "o", 34, "divisive-12 issue, 120 voters"),
        (lambda g: g[(g["mode"] == "issue") & (g.population == 635)],
         BLUE, "s", 30, "divisive-12 issue, 635 voters"),
        (lambda g: g[g.scenario == "harm-12"], AQUA, "^", 38, "harm-12 issue, 120 voters"),
    ]
    for ax, m in zip(axes.flat, models):
        ax.scatter(ic["sw_cntr_v_agr"], ic[ycol], s=14, color=RANDOM, linewidths=0, zorder=1)
        g = r[r.model == m]
        for f, c, mk, sz, _ in groups:
            sub = f(g)
            face = c if mk != "s" else SURFACE
            ax.scatter(sub["sw_cntr_v_agr"], sub[ycol], s=sz, marker=mk, facecolors=face,
                       edgecolors=SURFACE if mk != "s" else c, linewidths=1.2 if mk == "s" else 1.0,
                       alpha=0.9, zorder=2)
        p = plat[plat.model == m]
        ax.scatter(p["sw_cntr_v_agr"], p[ycol], s=90, marker="D", color=ORANGE,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        unreliable = m in UNRELIABLE
        ax.set_title(SHORT[m] + ("  (unreliable)" if unreliable else ""), loc="left",
                     color=MUTED if unreliable else INK, fontweight="semibold")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_ylim(0, 0.75)
    for ax in axes[-1]:
        ax.set_xlabel("Agreement")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles = [Line2D([], [], marker=mk, ls="", markerfacecolor=c if mk != "s" else SURFACE,
                      markeredgecolor=c, color=c, ms=7, label=lab)
               for _, c, mk, _, lab in groups]
    handles += [Line2D([], [], marker="D", ls="", color=ORANGE, ms=7,
                       label="divisive-12 platform (distinct elections)"),
                Line2D([], [], marker="o", ls="", color=RANDOM, ms=6, label="random voters (n=120)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01),
               labelcolor=INK2)
    fig.suptitle(f"Agreement vs {ylabel.lower()}, one panel per model  ·  each mark is one election",
                 x=0.125, ha="left", y=0.95, color=INK, fontsize=11, fontweight="semibold")
    save(fig, name, figs)


# (column, panel title, group, x limits, x ticks, source: "inst" per election / "pair" per issue pair)
MEASURES = [
    ("camp_balance", "Camp balance", "Bimodality", (0, 0.5), [0, 0.25, 0.5], "inst"),
    ("camp_separation", "Camp separation", "Bimodality", (0, 1), [0, 0.5, 1], "inst"),
    ("extremity", "Extremity", "Extremity", (0, 1), [0, 0.5, 1], "inst"),
    ("end_share", "End-party share", "Extremity", (0, 1), [0, 0.5, 1], "inst"),
    ("single_peaked", "Single-peaked share", "Extremity", (0, 1), [0, 0.5, 1], "inst"),
    ("constraint", "Constraint", "Issue alignment", (-0.15, 1), [0, 0.5, 1], "pair"),
    ("alignment", "Camp alignment", "Issue alignment", (-0.15, 1), [0, 0.5, 1], "pair"),
]


def fig_measures(r: pd.DataFrame, al: pd.DataFrame, icm: pd.DataFrame, figs: Path = FIGS) -> None:
    """Bimodality, extremity and issue alignment per model, issue mode with 120 voters."""
    src = {"inst": r[(r["mode"] == "issue") & (r["population"] == 120)],
           "pair": al[(al["mode"] == "issue") & (al["population"] == 120)]}
    models = RELIABLE + UNRELIABLE
    ypos = {m: i + (0.8 if m in UNRELIABLE else 0) for i, m in enumerate(models)}
    sep = (ypos[RELIABLE[-1]] + ypos[UNRELIABLE[0]]) / 2
    groups = [("divisive-12", BLUE, "o", -0.14), ("harm-12", AQUA, "^", 0.2)]

    fig, axes = plt.subplots(1, len(MEASURES), figsize=(13, 4.8), sharey=True,
                             gridspec_kw={"wspace": 0.14})
    for ax, (col, title, _, xlim, xticks, kind) in zip(axes, MEASURES):
        lo, hi = icm[col].quantile([0.025, 0.975])
        pad = max(0, 0.012 - (hi - lo)) / 2                   # keep a near-constant baseline visible
        ax.axvspan(lo - pad, hi + pad, color=RANDOM, alpha=0.35, lw=0, zorder=0)
        d = src[kind]
        for m in models:
            for sc, c, mk, dy in groups:
                v = d.loc[(d["model"] == m) & (d["scenario"] == sc), col].dropna()
                if v.empty:
                    continue
                y = ypos[m] + dy
                ax.scatter(v, np.full(len(v), y), s=9, color=c, alpha=0.3, marker=mk,
                           linewidths=0, zorder=2)
                ax.scatter(v.mean(), y, s=44, color=c, marker=mk, edgecolors=SURFACE,
                           linewidths=1.3, zorder=3)
        ax.axhline(sep, color=AXIS, lw=0.8)
        ax.set_title(title, color=INK2, loc="left", fontsize=9, fontweight="semibold")
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks, [f"{t:g}" for t in xticks])
        ax.grid(axis="y", visible=False)
    axes[0].set_ylim(max(ypos.values()) + 0.6, -0.6)
    axes[0].set_yticks(list(ypos.values()), [SHORT[m] for m in models])
    for label, m in zip(axes[0].get_yticklabels(), models):
        label.set_color(MUTED if m in UNRELIABLE else INK2)
    axes[0].text(-0.03, sep, "unreliable", transform=mpl.transforms.blended_transform_factory(
        axes[0].transAxes, axes[0].transData), ha="right", va="center", fontsize=7.5,
        color=MUTED, style="italic")

    # group headers spanning their panels
    for group in dict.fromkeys(m[2] for m in MEASURES):
        idx = [i for i, m in enumerate(MEASURES) if m[2] == group]
        x0, x1 = axes[idx[0]].get_position().x0, axes[idx[-1]].get_position().x1
        top = axes[0].get_position().y1 + 0.075
        fig.add_artist(Line2D([x0, x1], [top, top], transform=fig.transFigure, color=AXIS, lw=1))
        fig.text(x0, top + 0.012, group, color=INK, fontsize=10, fontweight="semibold", va="bottom")

    handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="divisive-12 (model mean)"),
        Line2D([], [], marker="^", ls="", color=AQUA, ms=7, label="harm-12 (model mean)"),
        Line2D([], [], marker="o", ls="", color=MUTED, alpha=0.5, ms=4,
               label="one issue (left five) or issue pair (right two)"),
        mpl.patches.Patch(color=RANDOM, alpha=0.5, label="random voters, 95% range"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06),
               labelcolor=INK2)
    fig.suptitle("Bimodality, extremity and issue alignment  ·  issue mode, 120 voters",
                 x=0.125, ha="left", y=1.06, color=INK, fontsize=11, fontweight="semibold")
    save(fig, "measures", figs)


def _seriate(M: pd.DataFrame) -> list:
    """Greedy order: start at the best-aligned issue, then always add the one most aligned with the last."""
    order = [M.mean().idxmax()]
    while len(order) < len(M):
        order.append(M.loc[order[-1]].drop(order).idxmax())
    return order


def fig_alignment(al: pd.DataFrame, figs: Path = FIGS) -> None:
    """Camp alignment between every pair of issues, mean over the reliable models."""
    s = al[(al["mode"] == "issue") & (al["population"] == 120) & al["model"].isin(RELIABLE)]
    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    vmin, vmax = 0.0, 0.5
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"wspace": 0.55})
    for ax, sc in zip(axes, ("divisive-12", "harm-12")):
        g = s[s["scenario"] == sc]
        pairs = g.groupby(["issue_a", "issue_b"])["alignment"].mean()
        issues = sorted(set(g["issue_a"]) | set(g["issue_b"]))
        M = pd.DataFrame(np.nan, index=issues, columns=issues)
        for (a, b), v in pairs.items():
            M.loc[a, b] = M.loc[b, a] = v
        order = _seriate(M)
        for i, a in enumerate(order):
            for j, b in enumerate(order):
                if a == b:
                    continue
                t = (np.clip(M.loc[a, b], vmin, vmax) - vmin) / (vmax - vmin)
                ax.add_patch(mpl.patches.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92,
                                                   color=cmap(t), lw=0))
                ax.text(j + 0.5, i + 0.5, f"{M.loc[a, b]:.2f}", ha="center", va="center",
                        fontsize=6.5, color="#ffffff" if t > 0.55 else INK)
        labels = [issue_label(q) for q in order]
        ax.set_xlim(0, len(order))
        ax.set_ylim(len(order), 0)
        ax.set_xticks(np.arange(len(order)) + 0.5, labels, rotation=40, ha="left",
                      rotation_mode="anchor", fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(len(order)) + 0.5, labels, fontsize=8)
        ax.grid(False)
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_visible(False)
        n_models = g["model"].nunique()
        ax.set_title(f"{sc}  ·  mean of {n_models} models", loc="left", color=INK,
                     fontweight="semibold", pad=88)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=axes, fraction=0.018, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("camp alignment (adjusted Rand index)", color=INK2)
    fig.suptitle("Do two issues split the voters into the same camps?  ·  issue mode, 120 voters, "
                 "reliable models", x=0.06, ha="left", y=1.1, color=INK, fontsize=11,
                 fontweight="semibold")
    save(fig, "alignment", figs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--indices", type=Path, default=RESULTS / "indices.csv",
                    help="output of compute_indices.py (default: %(default)s)")
    ap.add_argument("--alignment", type=Path,
                    help="alignment output of compute_indices.py (default: alignment.csv next to --indices)")
    ap.add_argument("--out-dir", type=Path, default=FIGS,
                    help="where to write the figures (default: %(default)s)")
    args = ap.parse_args()

    r = load(args.indices)
    ic = ic_baseline(path=args.indices.parent / "ic_baseline.csv")   # cached next to the indices
    fig_issues(r, ic, args.out_dir)
    fig_heatmap(r, args.out_dir)
    fig_map(r, ic, "sw_cntr_v_pol", "Polarization", "map_pol", args.out_dir)
    fig_map(r, ic, "sw_cntr_v_div", "Diversity", "map_div", args.out_dir)

    al_path = args.alignment or args.indices.parent / "alignment.csv"
    if not al_path.exists():
        print(f"skipping measures / alignment figures: {al_path} not found")
        return
    al = pd.read_csv(al_path)
    fig_measures(r, al, ic_measures(), args.out_dir)
    fig_alignment(al, args.out_dir)


if __name__ == "__main__":
    main()
