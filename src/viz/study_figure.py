"""Generate the study overview figure (figures/fig_study.pdf).

Boxes with a black header are the HTLeak protocol, grey boxes are standard
components, and white boxes are data and outputs. Partition bars show training,
validation, and test rows; thick lines mark boundaries that the leakage
assertions check. Every count is read from the shipped manifests, result
summaries, and configuration.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import style  # noqa: E402

OUTPUT = ROOT / "figures/fig_study.pdf"
INK = "#1A1A1A"
GREY = "#E6E6E6"
EDGE_STD = "#7A7A7A"
W = style.PAGE_IN
HEAD = 0.16          # header height (in)
PAD = 0.035          # padding below the header and above the box bottom (in)
FS, FS_HEAD = 6.3, 7.0
LH = FS * 1.22 / 72  # line height (in)
BAR = 0.22           # vertical space taken by a partition bar (in)
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten"}


def counts():
    """Counts shown in the figure, from the shipped files."""
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    graphs = pd.read_csv(ROOT / "results/census/graph_census.csv").n_graphs
    assert graphs.nunique() == 1
    rtl = json.load(open(ROOT / "results/independent/census.json"))
    fam = man.family.value_counts()
    held = fam[fam >= cfg["splits"]["p3_min_family_rows_hero"]]
    comp = pd.read_csv(ROOT / "results/census/components.csv").set_index("threshold")
    con = pd.read_csv(ROOT / "results/cv_summary/contrasts_vs_p1.csv")
    con = con[(con.unit == "p4_group_0.999") & (con.threshold_rule == "fixed")
              & (con.metric == "macro_f1") & con.p_bh.notna()]
    kal = pd.read_csv(ROOT / "results/published/kalais_case_study.csv")
    return {
        "rows": len(man), "free": int((man.label == 0).sum()),
        "graphs": int(graphs.iloc[0]), "modules": rtl["n_files"],
        "classifiers": kal.model.nunique(), "k": cfg["cv"]["outer_folds"],
        "r": len(cfg["cv"]["repetitions"]), "p3_rows": int(held.sum()),
        "p3_families": len(held),
        "taus": ", ".join(f"{t:g}" for t in cfg["splits"]["p4_sensitivity_thresholds"]),
        "groups": int(comp.loc[cfg["splits"]["p4_primary_threshold"], "n_p4_groups"]),
        "contrasts": len(con), "splits": len(cfg["deduplication"]["seeds"]),
    }


def frame(ax, x, y, w, h, kind, title):
    """Draw a box; return the y coordinate of its first text line."""
    if kind == "protocol":
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=INK, linewidth=1.1))
        ax.add_patch(Rectangle((x, y + h - HEAD), w, HEAD, facecolor=INK, edgecolor=INK,
                               linewidth=1.1))
        ax.text(x + w / 2, y + h - HEAD / 2, title, ha="center", va="center",
                fontsize=FS_HEAD, color="white")
    else:
        face = GREY if kind == "standard" else "white"
        edge = EDGE_STD if kind == "standard" else INK
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=0.6))
        ax.text(x + w / 2, y + h - HEAD / 2, title, ha="center", va="center",
                fontsize=FS_HEAD, style="italic", color=INK)
    return y + h - HEAD - PAD


def lines(ax, xc, ytop, items, size=FS):
    """Centred text lines from ytop downwards; return the y below the last line."""
    for i, text in enumerate(items):
        ax.text(xc, ytop - i * LH, text, ha="center", va="top", fontsize=size, color=INK)
    return ytop - len(items) * LH


def bar(ax, x, ytop, w, labels, fracs, checked):
    """Partition bar below ytop; thick boundaries are checked by the assertions."""
    h = BAR - 0.08
    y = ytop - 0.04 - h
    fills, colors = ["white", "#B8B8B8", "#4A4A4A"], [INK, INK, "white"]
    pos, edges = x, []
    for lab, f, fill, tc in zip(labels, fracs, fills, colors):
        ax.add_patch(Rectangle((pos, y), w * f, h, facecolor=fill, edgecolor=INK, linewidth=0.5))
        ax.text(pos + w * f / 2, y + h / 2, lab, ha="center", va="center", fontsize=FS,
                color=tc)
        pos += w * f
        edges.append(pos)
    if checked:
        for e in edges[:-1]:
            ax.plot([e, e], [y - 0.02, y + h + 0.02], color=INK, linewidth=1.6,
                    solid_capstyle="butt")
    return ytop - BAR


def arrow(ax, pts):
    """Polyline arrow through the given points, head at the last point."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, linewidth=0.7)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.7, color=INK, shrinkA=0, shrinkB=0))


def box_height(n_lines, extra=0.0):
    return HEAD + 2 * PAD + n_lines * LH + extra


def main():
    c = counts()
    m, g = 0.02, 0.12
    cw = (W - 2 * m - 2 * g) / 3
    x1, x2, x3 = m, m + cw + g, m + 2 * (cw + g)
    hA = box_height(4)
    hB = box_height(4, BAR)
    hC = box_height(5)
    legend, gap_bc, gap_ab, top = 0.17, 0.12, 0.14, 0.02
    yC = legend
    yB = yC + hC + gap_bc
    yA = yB + hB + gap_ab
    H = yA + hA + top

    style.apply()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Row A: inputs, preparation, census.
    t = frame(ax, x1, yA, cw, hA, "data", "Inputs")
    lines(ax, x1 + cw / 2, t, [
        f"HERO table ({c['rows']} rows, {c['free']} Trojan-free)",
        f"PT1721 RTL graphs ({c['graphs']} designs)",
        f"RISC-V and Web3 Verilog ({c['modules']} modules)",
        "Detector code released with HERO"])
    t = frame(ax, x2, yA, cw, hA, "standard", "Preparation")
    lines(ax, x2 + cw / 2, t, [
        "Median imputation, release-wide z-scores",
        r"Label-free cosine similarity $s$ before any split",
        "Design identifiers and base-circuit families",
        "Rename-invariant Verilog counts, node histograms"])
    t = frame(ax, x3, yA, cw, hA, "protocol", "Duplicate census")
    lines(ax, x3 + cw / 2, t, [
        r"Exact duplicates and near duplicates ($s \geq \tau$)",
        r"Similarity groups from the graph $s \geq \tau$",
        "Nearest neighbours of Trojan-free rows",
        "Run on all three releases"])

    # Row B: comparators, partitions and models, evaluation.
    t = frame(ax, x1, yB, cw, hB, "protocol", "Five comparators with leakage assertions")
    lines(ax, x1 + cw / 2, t, [
        "P1 rows, PX exact duplicates, P2 design identifiers",
        rf"P4 similarity groups ($\tau$ = {c['taus']})",
        f"P3 family holdout ({WORDS[c['p3_families']]} held-out families)",
        "Run fails if a row, a group, or for P4",
        r"a pair with $s \geq \tau$ crosses a boundary"])
    t = frame(ax, x2, yB, cw, hB, "standard", "Training, validation, and testing")
    t = lines(ax, x2 + cw / 2, t, [
        f"{c['k']} folds $\\times$ {c['r']} repetitions; P3 one fold per family"])
    t = bar(ax, x2 + 0.08, t, cw - 0.16, ["training", "validation", "test fold"],
            [0.5, 0.25, 0.25], checked=True)
    lines(ax, x2 + cw / 2, t, [
        "training rows fit preprocessing and models",
        "validation rows select configuration, stopping, threshold",
        "LR, RF, XGBoost, MLP; GCN, GAT, Hist. MLP on PT1721"])
    t = frame(ax, x3, yB, cw, hB, "protocol", "Common-population evaluation")
    lines(ax, x3 + cw / 2, t, [
        f"P1, PX, P2, P4 on the same {c['rows']} HERO rows",
        f"P3 against P1 on its {c['p3_rows']} held-out rows",
        "Pooled out-of-fold scores, majority-class floor",
        "Threshold 0.5 or selected on validation rows",
        f"Bootstrap over {c['groups']} groups, BH over {c['contrasts']} contrasts"])

    # Row C: diagnostics and outputs.
    wd = 2 * cw + g
    half = wd / 2
    t = frame(ax, x1, yC, wd, hC, "protocol", "Mechanism diagnostics on HERO")
    ax.plot([x1 + half, x1 + half], [yC + 0.05, t + 0.01], color=EDGE_STD, linewidth=0.5)
    lines(ax, x1 + half / 2, t, ["Released-pipeline replication"], size=FS_HEAD)
    lines(ax, x1 + half / 2, t - LH, [
        "As released, duplication, shuffling, filtering,",
        "and scaling use all rows before a 70/30 split",
        "Corrected, they use training rows only, under",
        f"P1, P4, and P3, with the same {WORDS[c['classifiers']]} classifiers"])
    xr = x1 + half
    lines(ax, xr + half / 2, t, ["Fixed-test removal"], size=FS_HEAD)
    tb = bar(ax, xr + 0.12, t - LH, half - 0.24, ["training, rows removed", "validation", "test"],
             [0.5, 0.25, 0.25], checked=False)
    lines(ax, xr + half / 2, tb, [
        "Targeted removal of test rows' near neighbours versus",
        f"class- and family-matched controls, {c['splits']} frozen splits"])
    t = frame(ax, x3, yC, cw, hC, "data", "Outputs")
    lines(ax, x3 + cw / 2, t, [
        "Residual contamination of each comparator",
        "Comparator scores on all three releases",
        "Released versus corrected pipeline scores",
        "Targeted removal versus matched controls",
        "Code, group maps, split manifests, predictions"])

    # Arrows.
    ya, yb, yc = yA + hA / 2, yB + hB / 2, yC + hC / 2
    arrow(ax, [(x1 + cw, ya), (x2, ya)])
    arrow(ax, [(x2 + cw, ya), (x3, ya)])
    gap_mid = yB + hB + gap_ab / 2
    arrow(ax, [(x3 + cw / 2, yA), (x3 + cw / 2, gap_mid), (x1 + cw / 2, gap_mid),
               (x1 + cw / 2, yB + hB)])
    arrow(ax, [(x1 + cw, yb), (x2, yb)])
    arrow(ax, [(x2 + cw, yb), (x3, yb)])
    arrow(ax, [(x3 + cw / 2, yB), (x3 + cw / 2, yC + hC)])
    arrow(ax, [(x1 + cw / 2, yB), (x1 + cw / 2, yC + hC)])
    arrow(ax, [(x2 + cw / 2, yB), (x2 + cw / 2, yC + hC)])
    arrow(ax, [(x1 + wd, yc), (x3, yc)])

    # Legend.
    ly = 0.03
    items = [("protocol", "HTLeak protocol (this paper)"), ("standard", "standard component"),
             ("data", "data and outputs")]
    lx = x1
    for kind, label in items:
        if kind == "protocol":
            ax.add_patch(Rectangle((lx, ly), 0.22, 0.09, facecolor=INK, edgecolor=INK,
                                   linewidth=0.8))
        else:
            ax.add_patch(Rectangle((lx, ly), 0.22, 0.09,
                                   facecolor=GREY if kind == "standard" else "white",
                                   edgecolor=EDGE_STD if kind == "standard" else INK,
                                   linewidth=0.6))
        ax.text(lx + 0.27, ly + 0.045, label, ha="left", va="center", fontsize=FS, color=INK)
        lx += 0.32 + 0.045 * len(label)
    ax.plot([lx + 0.05, lx + 0.05], [ly - 0.01, ly + 0.10], color=INK, linewidth=1.6)
    ax.text(lx + 0.12, ly + 0.045, "boundary checked by the leakage assertions",
            ha="left", va="center", fontsize=FS, color=INK)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    style.save(fig, OUTPUT)
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({W:.2f} x {H:.2f} in)")


if __name__ == "__main__":
    main()
