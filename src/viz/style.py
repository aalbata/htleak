"""Shared figure style: serif text at 6-8 pt, thin lines, column-sized
figures, and one colour per comparator and per model across all figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUMN_IN = 3.40   # template column width (246 pt)
PAGE_IN = 6.97     # template text width (504 pt)

PROTOCOL_LABEL = {
    "P1": "P1 rows",
    "PX": "PX exact duplicates",
    "P2": "P2 design identifiers",
    "P4_0p9999": r"P4 $\tau$=0.9999",
    "P4_0p9995": r"P4 $\tau$=0.9995",
    "P4_0p999": r"P4 $\tau$=0.999",
    "P3": "P3 family holdout",
    "P4log_0p999": r"P4 log features, $\tau$=0.999",
    "P4rank_0p999": r"P4 rank features, $\tau$=0.999",
    "P4raw_0p999": r"P4 raw features, $\tau$=0.999",
    "P4euc_0p999": "P4 Euclidean distance",
}
PROTOCOL_SHORT = {
    "P1": "P1", "PX": "PX", "P2": "P2", "P4_0p9999": "P4\n0.9999",
    "P4_0p9995": "P4\n0.9995", "P4_0p999": "P4\n0.999", "P3": "P3",
    "P4log_0p999": "P4 log\n0.999", "P4rank_0p999": "P4 rank\n0.999",
    "P4raw_0p999": "P4 raw\n0.999", "P4euc_0p999": "P4\nEuclid.",
}
PROTOCOL_ORDER = ["P1", "PX", "P2", "P4_0p9999", "P4_0p9995", "P4_0p999", "P3"]
PROTOCOL_COLOR = {
    "P1": "#3B6FB6", "PX": "#7FA7D9", "P2": "#E08E45", "P4_0p9999": "#C9B3E0",
    "P4_0p9995": "#9C7BC6", "P4_0p999": "#6A3FA0", "P3": "#4E9A5B",
}
MODEL_LABEL = {"logreg": "LR", "rf": "RF", "xgb": "XGBoost", "mlp": "MLP",
               "gcn": "GCN", "gat": "GAT", "meanpool_mlp": "Histogram MLP"}
MODEL_ORDER = ["logreg", "rf", "xgb", "mlp"]
MODEL_COLOR = {"logreg": "#1B5E8C", "rf": "#C0392B", "xgb": "#D68910", "mlp": "#5B7F2A"}
MODEL_MARKER = {"logreg": "o", "rf": "s", "xgb": "^", "mlp": "D"}
ARM_COLOR = {"targeted": "#C0392B", "control": "#3B6FB6", "family_control": "#4E9A5B"}
ARM_LABEL = {"targeted": "targeted near-neighbour removal",
             "control": "random removal, matched by class",
             "family_control": "random removal, matched by family and class"}


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 0.9,
        "lines.markersize": 3.2,
        "errorbar.capsize": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
    })


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02,
                metadata={"Creator": "Matplotlib", "Producer": "Matplotlib",
                          "Author": None, "Title": None, "Subject": None,
                          "Keywords": None, "CreationDate": None})
    plt.close(fig)
