"""Row-level account of Trojan-free detections in the repeated K-fold runs.

For every Trojan-free row and every comparator and model, records how often
(over repetitions) the row is predicted Trojan-free at the fixed 0.5
threshold, together with structural attributes of the row: whether another
Trojan-free row has an identical feature vector, its nearest Trojan-free and
Trojan-infected similarities, and its family.
Output: results/cv_summary/free_row_detection.csv and a compact summary.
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


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    y = hero["y"]
    Xs, _ = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    free = np.where(y == 0)[0]
    filled = np.where(np.isnan(hero["X"]), -np.inf, hero["X"])
    attrs = []
    for i in free:
        s = S[i].copy()
        s[i] = -np.inf
        twins = [j for j in free if j != i and np.array_equal(filled[i], filled[j])]
        attrs.append({
            "sample_id": int(i), "design_id": hero["design_id"][i],
            "family": hero["family"][i],
            "identical_free_twin": bool(twins),
            "max_sim_free": float(s[y == 0].max()),
            "max_sim_infected": float(s[y == 1].max()),
        })
    attrs = pd.DataFrame(attrs)
    preds = pd.concat([pd.read_parquet(p) for p in
                       sorted((ROOT / "results/cv/predictions").glob("*.parquet"))])
    test = preds[(preds.part == "test") & (preds.y_true == 0)]
    test = test.assign(detected=(test.y_prob < 0.5).astype(int))
    rate = (test.groupby(["protocol", "model", "sample_id"]).detected.mean()
                .rename("detection_rate").reset_index())
    out = rate.merge(attrs, on="sample_id")
    dest = ROOT / "results/cv_summary"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "free_row_detection.csv", index=False)
    summary = (out.groupby(["protocol", "model", "identical_free_twin"])
                  .detection_rate.agg(["mean", "count"]).reset_index())
    summary.to_csv(dest / "free_row_detection_summary.csv", index=False)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
