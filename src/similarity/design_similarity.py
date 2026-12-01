"""Rank correlation between a design's similarity to training data and its
per-design accuracy.

For each held-out design under P2: max cosine similarity (standardized
features; graphs use the node-type histogram) to any training design, vs
whether that design's test rows were classified correctly."""
import numpy as np
from scipy import stats
from sklearn.metrics.pairwise import cosine_similarity


def max_train_similarity(X, tr, te):
    sims = cosine_similarity(X[te], X[tr])
    return sims.max(axis=1)


def per_design_accuracy(design_id, te, y_true, y_pred):
    accs = {}
    d_te = np.asarray(design_id)[te]
    for d in np.unique(d_te):
        m = d_te == d
        accs[d] = float((np.asarray(y_true)[m] == np.asarray(y_pred)[m]).mean())
    return accs


def spearman_sim_acc(pairs):
    """pairs: list of (max_sim, acc). Returns rho, p, n.

    Similarities are rounded to 12 decimals before ranking so that identical
    representations, whose cosines differ only in the last floating-point
    bits, are treated as ties."""
    if len(pairs) < 3:
        return float("nan"), float("nan"), len(pairs)
    a = np.round(np.array([p[0] for p in pairs], dtype=float), 12)
    b = np.array([p[1] for p in pairs])
    if np.all(b == b[0]) or np.all(a == a[0]):
        return float("nan"), float("nan"), len(pairs)
    rho, p = stats.spearmanr(a, b)
    return float(rho), float(p), len(pairs)


def duplicate_report(X, tr=None, te=None, near=0.999):
    """Exact and near-duplicate rows; if tr/te given, count pairs spanning them."""
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)
    S = cosine_similarity(Xs)
    np.fill_diagonal(S, -np.inf)
    iu = np.triu_indices(len(X), k=1)
    _, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    exact = int(sum(int(c) * (int(c) - 1) // 2 for c in counts))  # strict row equality
    near_n = int((S[iu] >= near).sum())
    out = {"n_rows": int(len(X)), "exact_duplicate_pairs": exact,
           "near_duplicate_pairs": near_n, "near_threshold": near}
    if tr is not None and te is not None:
        cross = S[np.ix_(te, tr)]
        out["near_dup_pairs_spanning_train_test"] = int((cross >= near).sum())
        out["test_rows_with_near_dup_in_train"] = int(((cross >= near).any(axis=1)).sum())
    return out
