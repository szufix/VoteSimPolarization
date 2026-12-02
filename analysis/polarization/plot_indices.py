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

The grey cloud / line marked "random" is impartial culture (n=120, m=6),
computed once and cached in results/ic_baseline.csv.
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
    from .agreement import sw_cntr_v_agreement, sw_cntr_v_diversity, sw_cntr_v_polarization
else:            # python analysis/polarization/plot_indices.py
    from agreement import sw_cntr_v_agreement, sw_cntr_v_diversity, sw_cntr_v_polarization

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
def _ic(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    votes = np.array([rng.permutation(6) for _ in range(120)])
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--indices", type=Path, default=RESULTS / "indices.csv",
                    help="output of compute_indices.py (default: %(default)s)")
    ap.add_argument("--out-dir", type=Path, default=FIGS,
                    help="where to write the figures (default: %(default)s)")
    args = ap.parse_args()

    r = load(args.indices)
    ic = ic_baseline(path=args.indices.parent / "ic_baseline.csv")   # cached next to the indices
    fig_issues(r, ic, args.out_dir)
    fig_heatmap(r, args.out_dir)
    fig_map(r, ic, "sw_cntr_v_pol", "Polarization", "map_pol", args.out_dir)
    fig_map(r, ic, "sw_cntr_v_div", "Diversity", "map_div", args.out_dir)


if __name__ == "__main__":
    main()
