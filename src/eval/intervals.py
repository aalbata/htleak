"""t-distribution intervals, paired effects, Cohen's d, Benjamini-Hochberg."""
import numpy as np
from scipy import stats


def ci95_t(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n < 2:
        return float(v.mean()), float("nan"), n
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(h), n


def paired_effect(a, b):
    """a, b: arrays paired by seed. Returns dict for effect a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    d = a - b
    n = len(d)
    if n < 2:
        return {"mean_diff": float(d.mean()) if n else float("nan"),
                "ci95": float("nan"), "cohens_d": float("nan"),
                "t": float("nan"), "p": float("nan"), "n": n,
                "sd_diff": float("nan"), "mde80": float("nan")}
    t, p = stats.ttest_rel(a, b)
    sd = d.std(ddof=1)
    return {"mean_diff": float(d.mean()),
            "ci95": float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)),
            "cohens_d": float(d.mean() / sd) if sd > 0 else float("inf"),
            "t": float(t), "p": float(p), "n": n,
            "sd_diff": float(sd),
            "mde80": minimum_detectable_difference(sd, n)}


def minimum_detectable_difference(sd, n, alpha=0.05, power=0.80):
    """Smallest true mean difference that a two-sided paired t-test over n
    pairs detects with the given power, for paired differences with standard
    deviation sd: (t_{1-alpha/2, n-1} + t_{power, n-1}) * sd / sqrt(n)."""
    if n < 2:
        return float("nan")
    return float((stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1))
                 * sd / np.sqrt(n))


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank_from_end, i in enumerate(order[::-1]):
        rank = n - rank_from_end
        val = min(prev, p[i] * n / rank)
        adj[i] = val
        prev = val
    return adj
