"""Model-free residual contamination of every HERO comparator.

For each comparator, repetition, and outer fold of the repeated K-fold design,
records for every test row its maximum audit similarity to the outer training
pool (training plus validation rows). Reports the share of test rows whose
maximum reaches each threshold, the share of Trojan-free test rows with an
identical-label neighbour, and the training-pool sizes.
Output: results/cv_summary/contamination.csv (per comparator and repetition)
and contamination_summary.csv (means over repetitions).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import frozen_audit_representation, similarity_matrix  # noqa: E402
from src.data.load import load_hero  # noqa: E402
from src.run_cv import comparator_groups, held_out_families, outer_folds  # noqa: E402

LEVELS = [0.99, 0.999, 0.9995, 0.9999]


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    y, family = hero["y"], hero["family"]
    Xs, _ = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    thresholds = [float(t) for t in cfg["splits"]["p4_sensitivity_thresholds"]]
    groups, _ = comparator_groups(hero, S, thresholds,
                                  cfg["cv"].get("sensitivity_comparators", []))
    groups["P3"] = None
    families = held_out_families(family, cfg["splits"]["p3_min_family_rows_hero"])
    k = int(cfg["cv"]["outer_folds"])
    rows = []
    for protocol, g in groups.items():
        for rep in cfg["cv"]["repetitions"]:
            folds = outer_folds(protocol, y, g, family, families, rep, k)
            maxsim = np.full(len(y), np.nan)
            pool_size = np.full(len(y), np.nan)
            same_label = np.zeros(len(y), dtype=bool)
            for pool, te, _ in folds:
                cross = S[np.ix_(te, pool)]
                maxsim[te] = cross.max(axis=1)
                pool_size[te] = len(pool)
                for j, i in enumerate(te):
                    near = cross[j] >= cfg["splits"]["p4_primary_threshold"]
                    same_label[i] = bool((y[pool][near] == y[i]).any())
            tested = ~np.isnan(maxsim)
            row = {"protocol": protocol, "rep": rep, "n_tested": int(tested.sum()),
                   "mean_training_pool": float(np.nanmean(pool_size[tested])),
                   "median_max_similarity": float(np.median(maxsim[tested]))}
            for t in LEVELS:
                row[f"share_ge_{t:g}"] = float((maxsim[tested] >= t).mean())
            free = tested & (y == 0)
            row["free_rows_tested"] = int(free.sum())
            row["free_share_ge_0.999"] = float((maxsim[free] >= 0.999).mean())
            row["free_share_same_label_neighbour"] = float(same_label[free].mean())
            rows.append(row)
    out = ROOT / "results/cv_summary"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "contamination.csv", index=False)
    summary = df.drop(columns="rep").groupby("protocol").mean().reset_index()
    summary.to_csv(out / "contamination_summary.csv", index=False)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
