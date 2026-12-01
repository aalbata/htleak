"""One figure of the article and two additional detail figures, generated from
the result summaries.

  fig_comparators.pdf            pooled out-of-fold metrics with group-bootstrap intervals (article)
  fig_detail_removal.pdf         fixed-test removal diagnostic with two control types
  fig_detail_contamination.pdf   residual near-neighbour contamination per comparator
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.floors import all_infected_floor  # noqa: E402
from src.viz import style  # noqa: E402
import yaml  # noqa: E402

FIG = ROOT / "figures"


def hero_floor():
    """Majority-class floor of the full release, from the shipped row manifest."""
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    return all_infected_floor(man.label.to_numpy())


def fig_contamination():
    df = pd.read_csv(ROOT / "results/cv_summary/contamination_summary.csv").set_index("protocol")
    order = style.PROTOCOL_ORDER
    levels = [("share_ge_0.99", "0.99", "#BBBBBB"), ("share_ge_0.999", "0.999", "#555555"),
              ("share_ge_0.9999", "0.9999", "#000000")]
    fig, ax = plt.subplots(figsize=(style.COLUMN_IN, 1.75))
    x = np.arange(len(order))
    w = 0.26
    for j, (col, lab, color) in enumerate(levels):
        ax.bar(x + (j - 1) * w, 100 * df.loc[order, col], w, color=color,
               label=f"similarity $\\geq$ {lab}", linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([style.PROTOCOL_SHORT[p] for p in order])
    ax.set_ylabel("test rows with a training\nneighbour (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), handlelength=1.0,
              columnspacing=0.8)
    style.save(fig, FIG / "fig_detail_contamination.pdf")


def fig_comparators():
    pts = pd.read_csv(ROOT / "results/cv_summary/pooled_metrics.csv")
    pts = pts[(pts.unit == "p4_group_0.999") & (pts.threshold_rule == "fixed")]
    pts = pts[(pts.population == "all") | (pts.protocol == "P3")]
    pts = pts[~((pts.population == "p3") & (pts.protocol != "P3"))]
    panels = [("macro_f1", "macro-F1", None), ("balanced_accuracy", "balanced accuracy", 0.5),
              ("roc_auc", "ROC-AUC", 0.5)]
    order = style.PROTOCOL_ORDER[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_IN, 2.15), sharey=True)
    for ax, (metric, label, ref) in zip(axes, panels):
        for k, model in enumerate(style.MODEL_ORDER):
            g = pts[pts.model == model].set_index("protocol").reindex(order)
            y = np.arange(len(order)) + (k - 1.5) * 0.17
            ax.errorbar(g[metric], y,
                        xerr=[g[metric] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[metric]],
                        fmt=style.MODEL_MARKER[model], color=style.MODEL_COLOR[model],
                        elinewidth=0.6, capsize=1.2, markersize=2.8,
                        label=style.MODEL_LABEL[model])
        if ref is not None:
            ax.axvline(ref, color="0.5", lw=0.6, ls="--")
        if metric == "macro_f1":
            ax.axvline(hero_floor()["macro_f1"], color="0.5", lw=0.6, ls="--")
        ax.set_xlabel(label)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color="0.9", lw=0.4)
    axes[0].set_yticks(np.arange(len(order)))
    axes[0].set_yticklabels([style.PROTOCOL_LABEL[p] for p in order])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.06),
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, FIG / "fig_comparators.pdf")


def removal_floor():
    """Mean majority-class macro-F1 floor of the frozen P1 test sets."""
    import json
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv").set_index("sample_id")
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    vals = []
    for seed in cfg["deduplication"]["seeds"]:
        te = json.load(open(ROOT / f"data/manifests/split_hero_dedup_target_f0p00_seed{seed}.json"))["test_idx"]
        vals.append(all_infected_floor(man.loc[te, "label"].to_numpy())["macro_f1"])
    return float(np.mean(vals))


def fig_removal():
    agg = pd.read_csv(ROOT / "results/extension_summary/dedup_aggregated.csv")
    floor = removal_floor()
    fig, axes = plt.subplots(1, 4, figsize=(style.PAGE_IN, 1.75), sharey=True)
    for ax, model in zip(axes, style.MODEL_ORDER):
        g = agg[agg.model == model]
        for k, arm in enumerate(["targeted", "control", "family_control"]):
            h = g[g.arm == arm].sort_values("fraction")
            if arm != "targeted":
                h = pd.concat([g[(g.arm == "targeted") & (g.fraction == 0)], h])
            ax.errorbar(100 * h.fraction + (k - 1) * 2.0, h.macro_f1_mean,
                        yerr=h.macro_f1_ci95, marker="os^"[k], color=style.ARM_COLOR[arm],
                        markersize=2.8, elinewidth=0.6, capsize=1.2, lw=0.8,
                        label=style.ARM_LABEL[arm])
        ax.axhline(floor, color="0.5", lw=0.6, ls="--")
        ax.set_title(style.MODEL_LABEL[model])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(0.15, 0.85)
        ax.set_xlabel("candidates removed (%)")
    axes[0].set_ylabel("macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.5)
    style.save(fig, FIG / "fig_detail_removal.pdf")


def main():
    style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_contamination()
    if (ROOT / "results/cv_summary/pooled_metrics.csv").exists():
        fig_comparators()
    if (ROOT / "results/extension_summary/dedup_aggregated.csv").exists():
        fig_removal()
    print("paper figures written")


if __name__ == "__main__":
    main()
