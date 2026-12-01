"""Repeated K-fold evaluation of HERO with pooled out-of-fold predictions.

Each comparator partitions the evaluated rows into disjoint test folds, so in
every repetition each evaluated row receives exactly one out-of-fold
prediction. All row-level comparators therefore share one evaluation
population (the 907 released rows); family holdout evaluates the 877 rows of
the ten held-out families. Only the admissible training rows differ.

Comparators (group labels from src/audit/groups.py):
  P1        stratified row-level folds
  PX        exact-duplicate groups unioned with design identifiers
  P2        design-identifier groups
  P4_<t>    similarity-component groups unioned with design identifiers
  P4log, P4rank, P4raw, P4euc
            the same grouping on alternative representations or on a
            Euclidean-distance graph (sensitivity comparators in the config)
  P3        leave-one-family-out over families with at least 19 rows

Outputs (resumable, one file per comparator and repetition):
  results/cv/predictions/<protocol>_rep<r>.parquet
  results/cv/runs/<protocol>_rep<r>.csv
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import (  # noqa: E402
    assert_cluster_disjoint,
    assert_similarity_disjoint,
    frozen_audit_representation,
    max_cross_similarity,
    similarity_matrix,
    threshold_key,
)
from src.audit.groups import (  # noqa: E402
    design_groups,
    exact_duplicate_groups,
    p4_groups,
)
from src.audit.representations import (  # noqa: E402
    cosine_matrix,
    euclidean_matched_similarity,
    representation,
)
from src.data.load import load_hero  # noqa: E402
from src.models.tabular import fit_predict, preprocess  # noqa: E402

MODELS = ["logreg", "rf", "xgb", "mlp"]


def comparator_groups(hero, S, thresholds, sensitivity=()):
    """Group maps of every comparator and, for similarity-based comparators,
    the (similarity matrix, threshold) pair their splits must satisfy."""
    groups = {
        "P1": None,
        "PX": exact_duplicate_groups(hero["X"], hero["design_id"]),
        "P2": design_groups(hero["design_id"]),
    }
    checks = {}
    for t in thresholds:
        name = f"P4_{threshold_key(t)}"
        groups[name] = p4_groups(S, t, hero["design_id"])
        checks[name] = (S, float(t))
    for spec in sensitivity:
        Z = representation(hero["X"], spec["representation"])
        t = float(spec["threshold"])
        if spec.get("metric", "cosine") == "euclidean_matched_edges":
            S_alt, t = euclidean_matched_similarity(Z, t)
        else:
            S_alt = cosine_matrix(Z)
        groups[spec["name"]] = p4_groups(S_alt, t, hero["design_id"])
        checks[spec["name"]] = (S_alt, t)
    return groups, checks


def held_out_families(family, min_rows):
    counts = pd.Series(family).value_counts()
    return sorted(counts[counts >= min_rows].index)


def outer_folds(protocol, y, groups, family, families, seed, k):
    idx = np.arange(len(y))
    if protocol == "P3":
        return [(np.where(family != f)[0], np.where(family == f)[0], f)
                for f in families]
    if groups is None:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        parts = splitter.split(idx, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        parts = splitter.split(idx, y, groups)
    return [(np.sort(tr), np.sort(te), str(i)) for i, (tr, te) in enumerate(parts)]


def inner_split(pool, y, groups, seed, k):
    """First inner fold whose training and validation parts both contain two
    classes; the fold order is fixed by the seed."""
    zeros = np.zeros(len(pool))
    if groups is None:
        parts = StratifiedKFold(n_splits=k, shuffle=True,
                                random_state=seed).split(zeros, y[pool])
    else:
        parts = StratifiedGroupKFold(n_splits=k, shuffle=True,
                                     random_state=seed).split(zeros, y[pool], groups[pool])
    for j, (a, b) in enumerate(parts):
        tr, va = pool[a], pool[b]
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2:
            return np.sort(tr), np.sort(va), j
    raise RuntimeError("no inner fold with two classes in training and validation")


def run_protocol(hero, S, protocol, groups, cfg, rep, out, check):
    pred_path = out / "predictions" / f"{protocol}_rep{rep}.parquet"
    run_path = out / "runs" / f"{protocol}_rep{rep}.csv"
    if pred_path.exists() and run_path.exists():
        return
    y, design, family = hero["y"], hero["design_id"], hero["family"]
    k = int(cfg["cv"]["outer_folds"])
    k_in = int(cfg["cv"]["inner_folds"])
    families = held_out_families(family, cfg["splits"]["p3_min_family_rows_hero"])
    # Inner validation groups: the comparator's own groups; design identifiers
    # for P3, as in the single-split design.
    inner_groups = design_groups(design) if protocol == "P3" else groups
    folds = outer_folds(protocol, y, groups, family, families, rep, k)
    tested = np.concatenate([te for _, te, _ in folds])
    assert len(tested) == len(np.unique(tested)), "a row is tested twice"
    pred_rows, run_rows = [], []
    for pool, te, fold in folds:
        tr, va, inner_used = inner_split(pool, y, inner_groups, rep, k_in)
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        if groups is not None:
            assert_cluster_disjoint(groups, tr, va, te)
        if protocol == "P3":
            assert fold not in set(family[tr]) | set(family[va])
        if check is not None:
            assert_similarity_disjoint(check[0], check[1], tr, va, te)
        Xtr, Xva, Xte, _ = preprocess(hero["X"], tr, va, te)
        for model in MODELS:
            mcfg = cfg["models"]["tabular"][model]
            t0 = time.time()
            prob_te, prob_va, extras = fit_predict(
                model, mcfg["grid"], mcfg["fixed"], Xtr, y[tr], Xva, y[va], Xte, rep)
            for part, idx, prob in (("test", te, prob_te), ("val", va, prob_va)):
                pred_rows.append(pd.DataFrame({
                    "protocol": protocol, "model": model, "rep": rep, "fold": fold,
                    "part": part, "sample_id": idx, "y_true": y[idx],
                    "y_prob": np.asarray(prob, dtype=np.float64)}))
            run_rows.append({
                "protocol": protocol, "model": model, "rep": rep, "fold": fold,
                "inner_fold_used": inner_used,
                "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                "train_negatives": int((y[tr] == 0).sum()),
                "val_negatives": int((y[va] == 0).sum()),
                "test_negatives": int((y[te] == 0).sum()),
                "max_similarity_train_test": max_cross_similarity(S, tr, te),
                "chosen_config": json.dumps(extras["chosen_config"], sort_keys=True),
                "val_macro_f1": extras["val_macro_f1"],
                "seconds": time.time() - t0})
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    pd.concat(pred_rows, ignore_index=True).to_parquet(pred_path, index=False)
    pd.DataFrame(run_rows).to_csv(run_path, index=False)


def main(only=None):
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    Xs, _ = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    thresholds = [float(t) for t in cfg["splits"]["p4_sensitivity_thresholds"]]
    groups, checks = comparator_groups(hero, S, thresholds,
                                       cfg["cv"].get("sensitivity_comparators", []))
    groups["P3"] = None
    out = ROOT / "results/cv"
    out.mkdir(parents=True, exist_ok=True)
    protocols = list(groups) if only is None else [only]
    for protocol in protocols:
        for rep in cfg["cv"]["repetitions"]:
            t0 = time.time()
            run_protocol(hero, S, protocol, groups[protocol], cfg, rep, out,
                         checks.get(protocol))
            print(f"{protocol} rep{rep}: {time.time() - t0:.1f}s", flush=True)
    # Persist the group labels used by every comparator.
    pd.DataFrame({"sample_id": np.arange(len(hero["y"])),
                  **{f"group_{p}": g for p, g in groups.items() if g is not None}}
                 ).to_csv(out / "comparator_groups.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    main(**vars(ap.parse_args()))
