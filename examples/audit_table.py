"""Apply the HTLeak duplicate census and similarity grouping to your own table.

  python examples/audit_table.py TABLE.csv --label LABEL [--id ID_COLUMN]
         [--tau 0.999] [--folds 5] [--seed 0] [--out groups.csv]

TABLE.csv holds one design per row: numeric feature columns, a label column
with two classes, and optionally a column of design identifiers. The script

  1. counts exact duplicates and near duplicates (cosine similarity of the
     standardized features at or above tau);
  2. builds similarity groups at level tau, the connected components of the
     near-duplicate graph joined with the design identifiers;
  3. compares stratified random folds with stratified group folds by the share
     of test rows that keep a near-duplicate row in training;
  4. checks the leakage assertion (no pair at or above tau crosses a group
     fold) and stops with an error if it fails;
  5. writes the group and both fold assignments of every row to --out.

Nothing is uploaded; the table is read and written locally. Missing feature
values are replaced by the column median before standardization, as in the
audit representation of the study.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import (  # noqa: E402
    frozen_audit_representation,
    max_cross_similarity,
    similarity_matrix,
)
from src.audit.groups import p4_groups  # noqa: E402


def read_table(path, label, id_column):
    table = pd.read_csv(path)
    if label not in table.columns:
        raise SystemExit(f"label column '{label}' not found; columns are {list(table.columns)}")
    classes = sorted(table[label].dropna().unique().tolist())
    if len(classes) != 2 or table[label].isna().any():
        raise SystemExit(f"the label column must hold exactly two classes without gaps; "
                         f"found {classes}")
    y = (table[label] == classes[1]).astype(int).to_numpy()
    if id_column is None:
        design = np.array([f"row{i}" for i in range(len(table))])
    elif id_column in table.columns:
        design = table[id_column].astype(str).to_numpy()
    else:
        raise SystemExit(f"identifier column '{id_column}' not found")
    features = table.drop(columns=[c for c in (label, id_column) if c])
    other = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    if other:
        raise SystemExit(f"non-numeric feature columns: {other}; remove or encode them first")
    if features.shape[1] == 0:
        raise SystemExit("no feature columns found")
    return features.to_numpy(dtype=np.float64), y, design, classes


def share_with_neighbour(S, folds, tau):
    """Share of rows that, as test rows, have a training row at similarity >= tau."""
    hit = np.zeros(S.shape[0], dtype=bool)
    for train, test in folds:
        hit[test] = (S[np.ix_(test, train)] >= tau).any(axis=1)
    return float(hit.mean())


def audit(X, y, design, tau=0.999, n_folds=5, seed=0):
    """Census, groups, and fold comparison for one table. Returns a summary
    dictionary and a per-row data frame."""
    Xs, _ = frozen_audit_representation(X)
    S = similarity_matrix(Xs)
    n = len(y)
    iu = np.triu_indices(n, 1)
    filled = np.where(np.isnan(X), -np.inf, X)
    _, counts = np.unique(filled, axis=0, return_counts=True)
    groups = p4_groups(S, tau, design)
    sizes = np.bincount(groups)
    minority = int(min((y == 0).sum(), (y == 1).sum()))
    minority_groups = min(len(np.unique(groups[y == 0])), len(np.unique(groups[y == 1])))
    k = int(min(n_folds, minority, minority_groups))
    if k < 2:
        raise SystemExit("each class needs at least two rows in two different groups "
                         "to form folds")
    random_folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))
    group_folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed)
                       .split(X, y, groups))
    worst = max(max_cross_similarity(S, train, test) for train, test in group_folds)
    assert worst < tau, f"similarity leak under group folds: {worst:.6f} >= {tau}"
    for train, test in group_folds:
        assert not set(groups[train]) & set(groups[test]), "a group crosses a fold"
    fold_of = {}
    for name, folds in (("random_fold", random_folds), ("group_fold", group_folds)):
        column = np.empty(n, dtype=int)
        for i, (_, test) in enumerate(folds):
            column[test] = i
        fold_of[name] = column
    summary = {
        "rows": int(n),
        "rows_per_class": [int((y == 0).sum()), int((y == 1).sum())],
        "distinct_feature_rows": int(len(counts)),
        "exact_duplicate_pairs": int(sum(c * (c - 1) // 2 for c in counts)),
        "near_duplicate_pairs": int((S[iu] >= tau).sum()),
        "tau": float(tau),
        "groups": int(len(sizes)),
        "single_row_groups": int((sizes == 1).sum()),
        "largest_group_rows": int(sizes.max()),
        "groups_with_each_class": [int(len(np.unique(groups[y == 0]))),
                                   int(len(np.unique(groups[y == 1])))],
        "folds": k,
        "test_rows_with_training_neighbour_random_folds":
            share_with_neighbour(S, random_folds, tau),
        "test_rows_with_training_neighbour_group_folds":
            share_with_neighbour(S, group_folds, tau),
        "largest_similarity_across_group_folds": float(worst),
    }
    rows = pd.DataFrame({"row": np.arange(n), "design_id": design, "label": y,
                         "group": groups, "group_rows": sizes[groups], **fold_of})
    return summary, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("table")
    parser.add_argument("--label", required=True, help="name of the label column")
    parser.add_argument("--id", dest="id_column", default=None,
                        help="name of the design-identifier column (optional)")
    parser.add_argument("--tau", type=float, default=0.999,
                        help="similarity level of the grouping (default 0.999)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="htleak_groups.csv")
    args = parser.parse_args(argv)
    X, y, design, classes = read_table(args.table, args.label, args.id_column)
    summary, rows = audit(X, y, design, args.tau, args.folds, args.seed)
    rows.to_csv(args.out, index=False, lineterminator="\n")
    print(f"label classes: 0 = {classes[0]!r}, 1 = {classes[1]!r}")
    for key, value in summary.items():
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"{key.replace('_', ' ')}: {value}")
    print(f"group and fold assignments written to {args.out}")
    return summary


if __name__ == "__main__":
    main()
