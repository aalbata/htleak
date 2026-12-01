"""Model rankings per comparator, Kendall's tau, and explicit inversions."""
import itertools
import numpy as np
from scipy import stats


def rank_models(means: dict):
    """means: {model: mean_metric}. Returns models sorted best-first."""
    return sorted(means, key=lambda m: -means[m])


def kendall_between(means_a: dict, means_b: dict):
    models = sorted(set(means_a) & set(means_b))
    a = [means_a[m] for m in models]
    b = [means_b[m] for m in models]
    tau, p = stats.kendalltau(a, b)
    return float(tau), float(p), models


def inversions(means_a: dict, cis_a: dict, means_b: dict, cis_b: dict):
    """Pairs of models whose order swaps between protocol a and protocol b.
    Reports whether the gap under each protocol exceeded its paired CI width."""
    out = []
    models = sorted(set(means_a) & set(means_b))
    for m1, m2 in itertools.combinations(models, 2):
        da = means_a[m1] - means_a[m2]
        db = means_b[m1] - means_b[m2]
        if np.sign(da) != 0 and np.sign(db) != 0 and np.sign(da) != np.sign(db):
            wa = (cis_a.get(m1, np.nan) + cis_a.get(m2, np.nan))
            wb = (cis_b.get(m1, np.nan) + cis_b.get(m2, np.nan))
            out.append({"pair": f"{m1} vs {m2}",
                        "gap_a": float(da), "ci_width_a": float(wa),
                        "gap_a_exceeds_ci": bool(abs(da) > wa),
                        "gap_b": float(db), "ci_width_b": float(wb),
                        "gap_b_exceeds_ci": bool(abs(db) > wb)})
    return out
