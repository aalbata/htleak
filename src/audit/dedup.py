"""Training-set removal of near neighbours of a frozen test set, with class- and
family-matched random controls, for the fixed-test removal diagnostic."""
from __future__ import annotations

import numpy as np


def train_rows_near_test(S, tr, te, threshold):
    tr = np.asarray(tr, dtype=int)
    te = np.asarray(te, dtype=int)
    cross = np.asarray(S)[np.ix_(tr, te)]
    scores = cross.max(axis=1)
    return tr[scores >= threshold], scores[scores >= threshold]


def targeted_removal(flagged, scores, fraction):
    """Remove the most test-similar flagged training rows first."""
    flagged = np.asarray(flagged, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if fraction <= 0 or len(flagged) == 0:
        return np.array([], dtype=int)
    n = len(flagged) if fraction >= 1 else int(round(fraction * len(flagged)))
    n = max(1, min(n, len(flagged)))
    # Stable tie-break by sample id.
    order = np.lexsort((flagged, -scores))
    return np.sort(flagged[order[:n]])


def matched_random_removal(tr, y, target_removed, seed):
    """Randomly remove exactly the target count within each class."""
    tr = np.asarray(tr, dtype=int)
    y = np.asarray(y)
    target_removed = np.asarray(target_removed, dtype=int)
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(y[tr]):
        n = int((y[target_removed] == label).sum())
        candidates = tr[y[tr] == label]
        if n > len(candidates):
            raise ValueError(f"cannot remove {n} rows from class {label}")
        if n:
            selected.extend(rng.choice(candidates, size=n, replace=False).tolist())
    return np.sort(np.asarray(selected, dtype=int))


def family_matched_random_removal(tr, y, family, target_removed, seed):
    """Randomly remove exactly the target count within each (family, class)
    cell of the training partition."""
    tr = np.asarray(tr, dtype=int)
    y = np.asarray(y)
    family = np.asarray(family)
    target_removed = np.asarray(target_removed, dtype=int)
    rng = np.random.default_rng(seed)
    cells = sorted({(family[i], int(y[i])) for i in target_removed})
    selected = []
    for fam, label in cells:
        n = int(((family[target_removed] == fam) & (y[target_removed] == label)).sum())
        candidates = tr[(family[tr] == fam) & (y[tr] == label)]
        if n > len(candidates):
            raise ValueError(f"cannot remove {n} rows from cell {(fam, label)}")
        selected.extend(rng.choice(candidates, size=n, replace=False).tolist())
    return np.sort(np.asarray(selected, dtype=int))


def removal_diagnostics(S, threshold, y, tr_original, tr_kept, te, removed):
    y = np.asarray(y)
    tr_original = np.asarray(tr_original, dtype=int)
    tr_kept = np.asarray(tr_kept, dtype=int)
    te = np.asarray(te, dtype=int)
    removed = np.asarray(removed, dtype=int)
    cross = np.asarray(S)[np.ix_(tr_kept, te)]
    return {
        "n_train_original": int(len(tr_original)),
        "n_removed": int(len(removed)),
        "removed_negative": int((y[removed] == 0).sum()),
        "removed_positive": int((y[removed] == 1).sum()),
        "n_train_retained": int(len(tr_kept)),
        "retained_negative": int((y[tr_kept] == 0).sum()),
        "retained_positive": int((y[tr_kept] == 1).sum()),
        "remaining_near_pairs_train_test": int((cross >= threshold).sum()),
        "test_rows_with_near_neighbor_remaining": int(
            (cross >= threshold).any(axis=0).sum()
        ),
        "max_similarity_train_test": float(cross.max()),
    }

