"""Independent evaluation units of every HERO comparator and the outcomes of
family holdout by held-out family.

Outputs in results/cv_summary/:
  evaluation_units.csv    for each comparator, the number of indivisible units
                          in its evaluated population and how many of them
                          contain a Trojan-free row or an infected row
  resampling_units.csv    the same counts for the units resampled by the group
                          bootstrap (similarity groups at the primary threshold
                          and base-circuit families) in both populations
  p3_family_outcomes.csv  per held-out family, comparator (P1 on the same rows
                          and P3), and model: Trojan-free and infected recall
                          at threshold 0.5 over the repetitions
Every quantity follows from the group maps, labels, and pooled predictions
that the earlier stages write; no model is fitted here.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.weighted import roc_auc  # noqa: E402

MODELS = ["logreg", "rf", "xgb", "mlp"]


def unit_counts(units, y):
    """Number of units, of units with a Trojan-free row, with an infected row,
    and with both, and the size of the largest unit."""
    units = np.asarray(units)
    y = np.asarray(y)
    free = set(units[y == 0].tolist())
    infected = set(units[y == 1].tolist())
    sizes = pd.Series(units).value_counts()
    return {"n_units": int(len(sizes)),
            "units_with_trojan_free": int(len(free)),
            "units_with_infected": int(len(infected)),
            "units_with_both": int(len(free & infected)),
            "largest_unit_rows": int(sizes.max())}


def evaluation_units(man, groups, held):
    y = man.label.to_numpy()
    p3 = man.family.isin(held).to_numpy()
    rows = []
    comparators = ["P1"] + [c[len("group_"):] for c in groups.columns] + ["P3"]
    for comp in comparators:
        if comp == "P3":
            sel, units = p3, man.family.to_numpy()
        elif comp == "P1":
            sel, units = np.ones(len(y), dtype=bool), man.index.to_numpy()
        else:
            sel, units = np.ones(len(y), dtype=bool), groups[f"group_{comp}"].to_numpy()
        rows.append({"comparator": comp, "population": "p3" if comp == "P3" else "all",
                     "n_rows": int(sel.sum()), "n_trojan_free_rows": int((y[sel] == 0).sum()),
                     "n_infected_rows": int((y[sel] == 1).sum()),
                     **unit_counts(units[sel], y[sel])})
    return pd.DataFrame(rows)


def resampling_units(man, groups, held):
    y = man.label.to_numpy()
    p3 = man.family.isin(held).to_numpy()
    units = {"p4_group_0.999": groups["group_P4_0p999"].to_numpy(),
             "family": man.family.to_numpy()}
    rows = []
    for name, u in units.items():
        for pop, sel in (("all", np.ones(len(y), dtype=bool)), ("p3", p3)):
            rows.append({"unit": name, "population": pop, "n_rows": int(sel.sum()),
                         "n_trojan_free_rows": int((y[sel] == 0).sum()),
                         **unit_counts(u[sel], y[sel])})
    return pd.DataFrame(rows)


def family_outcomes(man, held):
    pred_dir = ROOT / "results/cv/predictions"
    frames = [pd.read_parquet(p) for p in sorted(pred_dir.glob("P1_rep*.parquet"))
              + sorted(pred_dir.glob("P3_rep*.parquet"))]
    test = pd.concat(frames, ignore_index=True)
    test = test[test.part == "test"].join(man[["family"]], on="sample_id")
    test = test[test.family.isin(held)]
    test = test.assign(pred=(test.y_prob >= 0.5).astype(int))
    rows = []
    for (protocol, family, model), g in test.groupby(["protocol", "family", "model"]):
        free, infected = g[g.y_true == 0], g[g.y_true == 1]
        reps = g.rep.nunique()
        aucs = [roc_auc(r.y_true.to_numpy(), r.y_prob.to_numpy())
                for _, r in g.groupby("rep") if r.y_true.nunique() == 2]
        rows.append({
            "protocol": protocol, "family": family, "model": model,
            "n_rows": int(g.sample_id.nunique()),
            "n_trojan_free": int(free.sample_id.nunique()),
            "n_infected": int(infected.sample_id.nunique()),
            "n_reps": int(reps),
            "trojan_free_predictions": int(len(free)),
            "trojan_free_correct": int((free.pred == 0).sum()),
            "trojan_free_recall": float((free.pred == 0).mean()) if len(free) else np.nan,
            "infected_recall": float((infected.pred == 1).mean()) if len(infected) else np.nan,
            "predicted_infected_share": float((g.pred == 1).mean()),
            "within_family_auc": float(np.mean(aucs)) if aucs else np.nan,
        })
    out = pd.DataFrame(rows)
    out["model"] = pd.Categorical(out.model, MODELS, ordered=True)
    return out.sort_values(["protocol", "family", "model"]).reset_index(drop=True)


def main():
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv").set_index("sample_id")
    groups = pd.read_csv(ROOT / "results/cv/comparator_groups.csv").set_index("sample_id")
    held = json.load(open(ROOT / "data/manifests/hero_p3_families.json"))["held_out_families"]
    out = ROOT / "results/cv_summary"
    out.mkdir(parents=True, exist_ok=True)
    ev = evaluation_units(man, groups, held)
    rs = resampling_units(man, groups, held)
    fo = family_outcomes(man, held)
    ev.to_csv(out / "evaluation_units.csv", index=False)
    rs.to_csv(out / "resampling_units.csv", index=False)
    fo.to_csv(out / "p3_family_outcomes.csv", index=False)
    print(ev.to_string())
    print(rs.to_string())


if __name__ == "__main__":
    main()
