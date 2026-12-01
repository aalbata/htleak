"""Detail figures for the single-split design (five seeds per protocol),
regenerated from results/summary and results/extension_summary.

  fig_detail_protocol_bars.pdf      macro-F1 by protocol for all datasets and models
  fig_detail_per_family.pdf         HERO macro-F1 per held-out family under P3
  fig_detail_pr_curves.pdf          Trojan-free precision-recall curves, best model
  fig_detail_similarity.pdf         per-design accuracy versus similarity to training
  fig_detail_kendall.pdf            Kendall rank correlation between comparator rankings
Whiskers are t-based 95% intervals over seeds (or over seed-by-family runs).
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import style  # noqa: E402

SUM = ROOT / "results/summary"
FIG = ROOT / "figures"
PROT = {p: style.PROTOCOL_LABEL[p] for p in ("P1", "P2", "P3")}
PCOL = {"P1": style.PROTOCOL_COLOR["P1"], "P2": style.PROTOCOL_COLOR["P2"],
        "P3": style.PROTOCOL_COLOR["P3"]}
DSNAME = {"hero": "HERO", "pt1721_ast": "PT1721 AST", "pt1721_dfg": "PT1721 DFG"}


def t_half_width(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def protocol_bars(agg):
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_IN, 1.9), sharey=True)
    for ax, ds in zip(axes, ["hero", "pt1721_ast", "pt1721_dfg"]):
        g = agg[agg.dataset == ds]
        models = [m for m in ["logreg", "rf", "xgb", "mlp", "gcn", "gat", "meanpool_mlp"]
                  if m in set(g.model)]
        x = np.arange(len(models))
        for k, prot in enumerate(["P1", "P2", "P3"]):
            h = g[g.protocol == prot].set_index("model").reindex(models)
            ax.bar(x + (k - 1) * 0.26, h.macro_f1_mean, 0.26, yerr=h.macro_f1_ci95,
                   color=PCOL[prot], label=PROT[prot], error_kw={"lw": 0.6, "capsize": 1.2})
        ax.set_xticks(x)
        ax.set_xticklabels([style.MODEL_LABEL[m].replace("Histogram ", "Hist. ")
                            for m in models])
        ax.set_title(DSNAME[ds])
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(loc="upper right", ncol=1)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, FIG / "fig_detail_protocol_bars.pdf")


def per_family(pr):
    g = pr[(pr.dataset == "hero") & (pr.protocol == "P3")]
    fams = sorted(g.fold.unique())
    fig, ax = plt.subplots(figsize=(style.PAGE_IN, 1.8))
    w = 0.2
    x = np.arange(len(fams))
    for k, m in enumerate(style.MODEL_ORDER):
        vals = [g[(g.model == m) & (g.fold == f)].macro_f1.mean() for f in fams]
        errs = [t_half_width(g[(g.model == m) & (g.fold == f)].macro_f1) for f in fams]
        ax.bar(x + (k - 1.5) * w, vals, w, yerr=errs, color=style.MODEL_COLOR[m],
               label=style.MODEL_LABEL[m], error_kw={"lw": 0.6, "capsize": 1.0})
    # Majority-class macro-F1 floor of each family's test set: n1 / (2 n1 + n0),
    # which is 0.5 when the test set has no Trojan-free row.
    for i, f in enumerate(fams):
        run = g[g.fold == f].iloc[0]
        n1, n0 = int(run.n_pos), int(run.n_test - run.n_pos)
        ax.hlines(n1 / (2 * n1 + n0), i - 0.45, i + 0.45, colors="k", linestyles="--",
                  linewidth=0.6, label="majority-class floor" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([f.upper() for f in fams])
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.legend(ncol=5, loc="upper right")
    style.save(fig, FIG / "fig_detail_per_family.pdf")


def pr_curves():
    curves = pd.read_csv(SUM / "pr_curve_points.csv")
    fig, ax = plt.subplots(figsize=(style.COLUMN_IN, 2.1))
    for prot in ["P1", "P2", "P3"]:
        g = curves[curves.protocol == prot]
        ax.plot(g.recall, g.precision, color=PCOL[prot],
                label=f"{PROT[prot]} ({style.MODEL_LABEL[g.model.iloc[0]]})")
    ax.set_xlabel("Trojan-free recall")
    ax.set_ylabel("Trojan-free precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    style.save(fig, FIG / "fig_detail_pr_curves.pdf")


def similarity(rq4):
    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE_IN, 1.9))
    for ax, (ds, m) in zip(axes, [("hero", "rf"), ("pt1721_ast", "gcn")]):
        g = rq4[(rq4.dataset == ds) & (rq4.model == m)]
        jitter = np.random.default_rng(0).uniform(-0.02, 0.02, len(g))
        ax.scatter(g.max_sim_to_train, g.accuracy + jitter, s=4, alpha=0.5,
                   color=style.MODEL_COLOR.get(m, "#555555"), linewidths=0)
        ax.set_xlabel("maximum cosine similarity to a training design")
        ax.set_ylabel("per-design accuracy")
        ax.set_title(f"{DSNAME[ds]}, {style.MODEL_LABEL[m]}")
        ax.set_ylim(-0.08, 1.08)
    fig.tight_layout(w_pad=1.0)
    style.save(fig, FIG / "fig_detail_similarity.pdf")


def kendall(tau):
    datasets = ["hero", "pt1721_ast", "pt1721_dfg"]
    pairs = ["P1-P2", "P1-P3", "P2-P3"]
    M = np.full((3, 3), np.nan)
    for i, ds in enumerate(datasets):
        for j, p in enumerate(pairs):
            v = tau[(tau.dataset == ds) & (tau.protocols == p)].kendall_tau
            if len(v):
                M[i, j] = v.iloc[0]
    fig, ax = plt.subplots(figsize=(style.COLUMN_IN, 1.6))
    im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels([p.replace("-", " vs ") for p in pairs])
    ax.set_yticks(range(3))
    ax.set_yticklabels([DSNAME[d] for d in datasets])
    for i in range(3):
        for j in range(3):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Kendall rank correlation", fraction=0.05, pad=0.03)
    style.save(fig, FIG / "fig_detail_kendall.pdf")


def main():
    style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(SUM / "aggregated.csv")
    pr = pd.read_csv(SUM / "per_run.csv")
    protocol_bars(agg)
    per_family(pr)
    pr_curves()
    similarity(pd.read_csv(SUM / "rq4_perdesign.csv"))
    kendall(pd.read_csv(SUM / "rq3_tau.csv"))
    print("single-split detail figures written")


if __name__ == "__main__":
    main()
