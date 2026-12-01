"""Duplication facts and group-level intervals for the released HERO pipeline.

Outputs in results/published/:
  duplication_facts.json   what the released duplication loop copies, and how
                           many test rows of the released split coincide with
                           a training row in the features that the pipeline
                           retains and in all released features
  corrected_intervals.csv  for every corrected design (row-level folds, P4
                           groups, family holdout) and released classifier,
                           the pooled out-of-fold macro-F1, its group-bootstrap
                           interval, and the majority-class floor of the
                           evaluated rows

The intervals use the bootstrap of src/analysis/cv_analysis.py (same units,
replicates, and seed). The identifier sample_id of corrected_predictions.parquet
numbers the complete rows of the release from zero; it is mapped back to the
row numbers of the full table before groups and families are attached. No
model is fitted here.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import shuffle as sk_shuffle

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analysis.cv_analysis import unit_weights  # noqa: E402
from src.data.load import load_hero  # noqa: E402
from src.eval.floors import all_infected_floor  # noqa: E402
from src.eval.weighted import all_metrics, all_metrics_batch  # noqa: E402
from src.published.kalais_case_study import (  # noqa: E402
    correlation_drop,
    encode,
    oversample,
    read_release,
)

DESIGNS = ["corrected_P1", "corrected_P4", "corrected_P3"]


def identical_rows(x, train, test):
    keys = {r.tobytes() for r in np.ascontiguousarray(x[train])}
    return np.array([r.tobytes() in keys for r in np.ascontiguousarray(x[test])])


def duplication_facts(raw, split_seed=1):
    """Counts that follow from the released preprocessing and split alone."""
    clean = raw.dropna().reset_index(drop=True)
    tagged = clean.assign(_source=np.arange(len(clean)))
    grown = oversample(tagged)
    copies = grown.iloc[len(clean):]
    free = set(clean.index[clean["Label"] == "'Trojan Free'"].tolist())
    data = encode(grown.drop(columns=["_source"]))
    data = sk_shuffle(data, random_state=42)
    retained = data.drop(columns=correlation_drop(data))
    y = retained["Label"].to_numpy()
    x_retained = MinMaxScaler().fit_transform(retained.drop(columns=["Label"]))
    x_all = MinMaxScaler().fit_transform(data.drop(columns=["Label"]))
    train, test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=split_seed)
    same_retained = identical_rows(x_retained, train, test)
    same_all = identical_rows(x_all, train, test)
    return {
        "complete_rows": int(len(clean)),
        "trojan_free_rows": int(len(free)),
        "appended_copies": int(len(copies)),
        "copies_of_trojan_free_rows": int(copies["_source"].isin(free).sum()),
        "distinct_rows_copied": int(copies["_source"].nunique()),
        "trojan_free_rows_never_copied": int(len(free - set(copies["_source"].tolist()))),
        "largest_number_of_copies_of_one_row": int(copies["_source"].value_counts().max()),
        "split_seed": int(split_seed),
        "test_rows": int(len(test)),
        "trojan_free_test_rows": int((y[test] == 0).sum()),
        "features_released": int(x_all.shape[1]),
        "features_retained": int(x_retained.shape[1]),
        "test_rows_identical_in_retained_features": int(same_retained.sum()),
        "trojan_free_test_rows_identical_in_retained_features":
            int((same_retained & (y[test] == 0)).sum()),
        "test_rows_identical_in_all_features": int(same_all.sum()),
        "trojan_free_test_rows_identical_in_all_features":
            int((same_all & (y[test] == 0)).sum()),
    }


def corrected_intervals(cfg, hero, predictions, groups_all):
    complete = np.where(~np.isnan(hero["X"]).any(axis=1))[0]
    y_all = np.asarray(hero["y"])
    units = {"p4_group_0.999": groups_all, "family": pd.factorize(hero["family"])[0]}
    B = int(cfg["inference"]["bootstrap_replicates"])
    rows = []
    for unit_name, unit_of_row in units.items():
        rng = np.random.default_rng(int(cfg["inference"]["bootstrap_seed"]))
        for design in DESIGNS:
            sub = predictions[predictions.design == design]
            ids = np.sort(sub.sample_id.unique())
            original = complete[ids]
            assert (sub.groupby("sample_id").y_true.first().loc[ids].to_numpy()
                    == y_all[original]).all()
            floor = all_infected_floor(y_all[original])
            evaluated_units = unit_of_row[original]
            W = unit_weights(evaluated_units, rng, B)
            for model in sorted(sub.model.unique()):
                point, boot = [], []
                for _, g in sub[sub.model == model].groupby("rep"):
                    g = g.set_index("sample_id").loc[ids]
                    args = (g.y_true.to_numpy(), g.score.to_numpy(), g.pred.to_numpy())
                    point.append(all_metrics(*args, None)["macro_f1"])
                    boot.append(all_metrics_batch(*args, W)["macro_f1"])
                with np.errstate(all="ignore"):
                    replicate = np.nanmean(np.stack(boot), axis=0)
                replicate = replicate[~np.isnan(replicate)]
                lo, hi = np.percentile(replicate, [2.5, 97.5])
                rows.append({
                    "unit": unit_name, "design": design, "model": model,
                    "n_rows": int(len(ids)),
                    "n_units": int(len(np.unique(evaluated_units))),
                    "n_units_with_trojan_free":
                        int(len(np.unique(evaluated_units[y_all[original] == 0]))),
                    "n_reps": int(len(point)),
                    "floor_macro_f1": floor["macro_f1"],
                    "macro_f1": float(np.mean(point)),
                    "macro_f1_lo": float(lo), "macro_f1_hi": float(hi),
                    "interval_above_floor": bool(lo > floor["macro_f1"]),
                })
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    out = ROOT / "results/published"
    raw = read_release(cfg)
    facts = duplication_facts(raw)
    stored = pd.read_csv(out / "kalais_case_study.csv")
    stored = stored[(stored.design == "as_released") & (stored.split_seed == 1)].iloc[0]
    assert facts["test_rows_identical_in_retained_features"] == int(
        stored.test_rows_with_identical_training_row)
    assert facts["complete_rows"] + facts["appended_copies"] == int(
        stored.n_rows_after_duplication)
    with open(out / "duplication_facts.json", "w", newline="\n") as f:
        json.dump(facts, f, indent=2)
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    groups = (pd.read_csv(ROOT / "results/cv/comparator_groups.csv")
              .set_index("sample_id")["group_P4_0p999"].to_numpy())
    predictions = pd.read_parquet(out / "corrected_predictions.parquet")
    table = corrected_intervals(cfg, hero, predictions, groups)
    table.to_csv(out / "corrected_intervals.csv", index=False, lineterminator="\n")
    print(json.dumps(facts, indent=1))
    print(table[table.unit == "p4_group_0.999"]
          [["design", "model", "macro_f1", "macro_f1_lo", "macro_f1_hi", "floor_macro_f1",
            "interval_above_floor"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
