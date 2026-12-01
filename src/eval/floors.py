"""Majority-class reference values for a labelled population.

The constant classifier that predicts Trojan-infected (class 1) for every row
has accuracy n1/n, balanced accuracy 0.5, macro-F1 equal to half the class-1
F1 score 2*n1/(2*n1 + n0), and Trojan-free recall 0. The precision-recall
baseline of the Trojan-free class is its prevalence n0/n.
"""
from __future__ import annotations

import numpy as np


def all_infected_floor(y):
    y = np.asarray(y).astype(int)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    n = n1 + n0
    f1_pos = 2 * n1 / (2 * n1 + n0) if n1 else 0.0
    return {"n": n, "n_infected": n1, "n_free": n0, "accuracy": n1 / n,
            "macro_f1": f1_pos / 2, "balanced_accuracy": 0.5,
            "free_prevalence": n0 / n}
