"""Pooled versus within-family ROC-AUC for the HERO repeated K-fold runs.

Pooled ROC-AUC ranks all evaluated rows together. Within-family ROC-AUC is
computed separately for each family that contains both classes among the
evaluated rows and then averaged with equal family weights; it measures
whether a Trojan-free design scores below the infected designs of its own
family, which presupposes that the family is known at test time.
Output: results/cv_summary/within_family_auc.csv
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.weighted import roc_auc  # noqa: E402


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv").set_index("sample_id")
    preds = pd.concat([pd.read_parquet(p) for p in
                       sorted((ROOT / "results/cv/predictions").glob("*.parquet"))])
    test = preds[preds.part == "test"].join(man[["family"]], on="sample_id")
    p3_rows = set(test[test.protocol == "P3"].sample_id)
    rows = []
    for (protocol, model), g in test.groupby(["protocol", "model"]):
        for pop in (("all", "p3") if protocol != "P3" else ("p3",)):
            h = g if pop == "all" else g[g.sample_id.isin(p3_rows)]
            pooled, within, nfam = [], [], []
            for rep, r in h.groupby("rep"):
                pooled.append(roc_auc(r.y_true.to_numpy(), r.y_prob.to_numpy()))
                fam_auc = [roc_auc(f.y_true.to_numpy(), f.y_prob.to_numpy())
                           for _, f in r.groupby("family") if f.y_true.nunique() == 2]
                within.append(float(np.mean(fam_auc)))
                nfam.append(len(fam_auc))
            rows.append({"protocol": protocol, "model": model, "population": pop,
                         "pooled_auc": float(np.mean(pooled)),
                         "within_family_auc": float(np.mean(within)),
                         "families_with_both_classes": int(np.median(nfam))})
    out = ROOT / "results/cv_summary"
    df = pd.DataFrame(rows)
    df.to_csv(out / "within_family_auc.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
