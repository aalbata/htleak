"""Pooled out-of-fold metrics for the PT1721 repeated K-fold runs.

Populations:
  all23   every graph (P1 only)
  fam16   the 16 graphs of RS232 and PIC16F84, evaluated under P1 and under
          family holdout (P3), so both comparators share one population
Metrics are computed per repetition on pooled predictions at the fixed 0.5
threshold and averaged over repetitions; the minimum and maximum over
repetitions are reported. With nine families, no resampling interval is
computed. Output: results/graph_cv_summary/pooled_metrics.csv
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.weighted import all_metrics  # noqa: E402

METRICS = ["macro_f1", "balanced_accuracy", "roc_auc", "accuracy", "recall_free",
           "mcc"]


def main():
    pred = pd.concat([pd.read_parquet(p) for p in
                      sorted((ROOT / "results/graph_cv/predictions").glob("*.parquet"))])
    test = pred[pred.part == "test"]
    fam16 = {"rs232", "pic16f84"}
    rows = []
    for (ds, protocol, model), g in test.groupby(["dataset", "protocol", "model"]):
        pops = {"all23": g} if protocol == "P1" else {}
        pops["fam16"] = g[g.family.isin(fam16)]
        for pop, h in pops.items():
            per_rep = []
            free_correct = free_predictions = labelled_free = 0
            for rep, r in h.groupby("rep"):
                r = r.sort_values("sample_id")
                assert r.sample_id.is_unique
                y, p = r.y_true.to_numpy(), r.y_prob.to_numpy()
                per_rep.append(all_metrics(y, p, (p >= 0.5).astype(int)))
                free_predictions += int((y == 0).sum())
                free_correct += int(((y == 0) & (p < 0.5)).sum())
                labelled_free += int((p < 0.5).sum())
            row = {"dataset": ds, "protocol": protocol, "model": model, "population": pop,
                   "n_graphs": int(h.sample_id.nunique()),
                   "n_free": int((h.drop_duplicates("sample_id").y_true == 0).sum()),
                   "n_reps": len(per_rep),
                   # Trojan-free predictions over all repetitions and how many
                   # of them are correct at threshold 0.5.
                   "free_predictions": free_predictions, "free_correct": free_correct,
                   # Share of all predictions that carry the Trojan-free label.
                   "share_labelled_free": labelled_free / (len(per_rep) * h.sample_id.nunique())}
            for m in METRICS:
                v = np.array([d[m] for d in per_rep], dtype=float)
                row[m] = float(np.nanmean(v))
                row[f"{m}_min"] = float(np.nanmin(v)) if np.isfinite(v).any() else np.nan
                row[f"{m}_max"] = float(np.nanmax(v)) if np.isfinite(v).any() else np.nan
            rows.append(row)
    out = ROOT / "results/graph_cv_summary"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pooled_metrics.csv", index=False)
    print(df[["dataset", "protocol", "model", "population", "n_graphs", "macro_f1",
              "balanced_accuracy", "roc_auc", "recall_free"]].round(3).to_string())


if __name__ == "__main__":
    main()
