"""Detail figure for the single-split P4 design: HERO macro-F1 under P1
and P4 at three thresholds (five seeds; t-based 95% intervals)."""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import style  # noqa: E402

SUMMARY = ROOT / "results/extension_summary"
FIG = ROOT / "figures"


def p4_threshold_figure(p4, dedup):
    baseline = dedup[dedup.arm.eq("targeted") & dedup.fraction.eq(0.0)].set_index("model")
    models = style.MODEL_ORDER
    thresholds = sorted(p4.threshold.unique())
    series = [("P1", baseline.reindex(models), style.PROTOCOL_COLOR["P1"])]
    keys = {0.999: "P4_0p999", 0.9995: "P4_0p9995", 0.9999: "P4_0p9999"}
    for t in thresholds:
        g = p4[np.isclose(p4.threshold, t)].set_index("model").reindex(models)
        series.append((rf"P4 $\tau$={t:g}", g, style.PROTOCOL_COLOR[keys[round(t, 4)]]))
    x = np.arange(len(models))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(style.COLUMN_IN, 1.9))
    for j, (label, g, color) in enumerate(series):
        ax.bar(x + (j - (len(series) - 1) / 2) * w, g.macro_f1_mean, w,
               yerr=g.macro_f1_ci95, color=color, label=label,
               error_kw={"lw": 0.6, "capsize": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels([style.MODEL_LABEL[m] for m in models])
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.legend(ncol=2, loc="upper right")
    style.save(fig, FIG / "fig_detail_p4_single_split.pdf")


def main():
    style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    p4 = pd.read_csv(SUMMARY / "p4_aggregated.csv")
    dedup = pd.read_csv(SUMMARY / "dedup_aggregated.csv")
    p4_threshold_figure(p4, dedup)
    print("extension figure written")


if __name__ == "__main__":
    main()
