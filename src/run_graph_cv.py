"""Repeated K-fold evaluation of the PT1721 graph release with pooled
out-of-fold predictions.

  P1   stratified 5-fold over the 23 graphs (each graph tested once per
       repetition); design identifiers are unique, so P2 coincides with P1
  P3   leave-one-family-out over the two multi-member families (RS232 and
       PIC16F84); the evaluated population is their 16 graphs

Validation rows are carved from each training pool with a stratified split
(two classes required in training and validation). Outputs:
  results/graph_cv/predictions/<dataset>_<protocol>_rep<r>.parquet
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load import load_pt1721  # noqa: E402
from src.models.graph import fit_predict_graph  # noqa: E402

MODELS = ["gcn", "gat", "meanpool_mlp"]


def inner_split(pool, y, seed, k=4):
    parts = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(
        np.zeros(len(pool)), y[pool])
    for a, b in parts:
        tr, va = pool[a], pool[b]
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2:
            return np.sort(tr), np.sort(va)
    raise RuntimeError("no admissible inner split")


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    out = ROOT / "results/graph_cv/predictions"
    out.mkdir(parents=True, exist_ok=True)
    for name in ["pt1721_ast", "pt1721_dfg"]:
        ds = load_pt1721(ROOT / cfg["data"]["extracted"][name], name)
        y = ds["y"]
        for rep in cfg["cv"]["repetitions"]:
            designs = {
                "P1": [(np.sort(a), np.sort(b), str(i)) for i, (a, b) in enumerate(
                    StratifiedKFold(5, shuffle=True, random_state=rep).split(np.zeros(len(y)), y))],
                "P3": [(np.where(ds["family"] != f)[0], np.where(ds["family"] == f)[0], f)
                       for f in cfg["splits"]["p3_families_pt1721"]],
            }
            for protocol, folds in designs.items():
                path = out / f"{name}_{protocol}_rep{rep}.parquet"
                if path.exists():
                    continue
                rows = []
                for pool, te, fold in folds:
                    tr, va = inner_split(pool, y, rep)
                    assert not (set(tr) & set(te)) and not (set(va) & set(te))
                    if protocol == "P3":
                        assert fold not in set(ds["family"][tr]) | set(ds["family"][va])
                    for model in MODELS:
                        g = cfg["models"]["graph"][model]
                        prob_te, prob_va, extras = fit_predict_graph(
                            model, g["grid"], g["fixed"], ds["graphs"], y, tr, va, te,
                            ds["vocab"], rep)
                        for part, idx, prob in (("test", te, prob_te), ("val", va, prob_va)):
                            rows.append(pd.DataFrame({
                                "dataset": name, "protocol": protocol, "model": model,
                                "rep": rep, "fold": fold, "part": part, "sample_id": idx,
                                "design_id": ds["design_id"][idx], "family": ds["family"][idx],
                                "y_true": y[idx], "y_prob": np.asarray(prob, float)}))
                pd.concat(rows, ignore_index=True).to_parquet(path, index=False)
                print(f"{name} {protocol} rep{rep} done", flush=True)


if __name__ == "__main__":
    main()
