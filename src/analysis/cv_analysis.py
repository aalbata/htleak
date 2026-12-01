"""Pooled out-of-fold metrics, cluster-bootstrap intervals, and paired
comparator contrasts for the repeated K-fold HERO experiment.

For each comparator, model, and repetition the out-of-fold test predictions
cover every evaluated row exactly once. A metric is computed on the pooled
predictions of one repetition and then averaged over repetitions. Intervals
resample independent units (similarity groups at the primary threshold;
base-circuit families as a sensitivity analysis) with replacement and
recompute every repetition's metric on the resampled rows. Contrasts against
P1 use the same resampled rows for both comparators.

Operating thresholds:
  fixed       0.5 on the predicted infection probability
  validation  per-fold threshold chosen on that fold's validation rows only

Outputs in results/cv_summary/.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.intervals import benjamini_hochberg  # noqa: E402
from src.eval.weighted import all_metrics, all_metrics_batch  # noqa: E402

METRICS = ["macro_f1", "balanced_accuracy", "roc_auc", "pr_auc_free", "mcc",
           "accuracy", "recall_free", "precision_free"]
MODELS = ["logreg", "rf", "xgb", "mlp"]
DECLARED = ["PX", "P2", "P4_0p999", "P4_0p9995", "P4_0p9999", "P3"]
DECLARED_METRICS = ["macro_f1", "balanced_accuracy", "roc_auc"]


def validation_threshold(y_val, p_val):
    """Threshold maximising validation macro-F1; ties go to the value closest
    to 0.5. Candidates are 0.5 and midpoints of sorted distinct scores."""
    from src.eval.weighted import threshold_metrics
    s = np.unique(p_val)
    cands = np.unique(np.r_[0.5, (s[:-1] + s[1:]) / 2]) if len(s) > 1 else np.array([0.5])
    best, best_t = -1.0, 0.5
    for t in sorted(cands, key=lambda c: (abs(c - 0.5), c)):
        f = threshold_metrics(y_val, (p_val >= t).astype(int))["macro_f1"]
        if f > best + 1e-12:
            best, best_t = f, float(t)
    return best_t


def load_predictions(cv_dir):
    frames = [pd.read_parquet(p) for p in sorted((cv_dir / "predictions").glob("*.parquet"))]
    return pd.concat(frames, ignore_index=True)


def attach_thresholds(pred):
    val = pred[pred.part == "val"]
    thr = (val.groupby(["protocol", "model", "rep", "fold"])
              .apply(lambda g: validation_threshold(g.y_true.to_numpy(), g.y_prob.to_numpy()),
                     include_groups=False)
              .rename("val_threshold").reset_index())
    test = pred[pred.part == "test"].merge(thr, on=["protocol", "model", "rep", "fold"])
    test["yhat_fixed"] = (test.y_prob >= 0.5).astype(int)
    test["yhat_val"] = (test.y_prob >= test.val_threshold).astype(int)
    return test, thr


def arrays(test, protocol, model, rows):
    """Per-repetition arrays aligned to `rows` (sorted sample ids)."""
    out = []
    g = test[(test.protocol == protocol) & (test.model == model)]
    for rep, h in g.groupby("rep"):
        h = h.set_index("sample_id").loc[rows]
        out.append((h.y_true.to_numpy(), h.y_prob.to_numpy(),
                    h.yhat_fixed.to_numpy(), h.yhat_val.to_numpy()))
    return out


def rep_mean(arrs, w, rule):
    vals = []
    for y, p, hf, hv in arrs:
        vals.append(all_metrics(y, p, hf if rule == "fixed" else hv, w))
    return {m: float(np.nanmean([v[m] for v in vals])) for m in METRICS}, vals


def rep_mean_batch(arrs, W, rule):
    """Replicate-by-metric matrix: each repetition's metric on every weighted
    replicate, averaged over repetitions (NaN-aware, as in rep_mean)."""
    per_rep = []
    for y, p, hf, hv in arrs:
        m = all_metrics_batch(y, p, hf if rule == "fixed" else hv, W)
        per_rep.append(np.column_stack([m[k] for k in METRICS]))
    stacked = np.stack(per_rep)
    with np.errstate(all="ignore"):
        return np.nanmean(stacked, axis=0)


def unit_weights(units, rng, B):
    uniq, inv = np.unique(units, return_inverse=True)
    draws = rng.integers(0, len(uniq), size=(B, len(uniq)))
    counts = np.zeros((B, len(uniq)))
    for b in range(B):
        counts[b] = np.bincount(draws[b], minlength=len(uniq))
    return counts[:, inv]


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    cv_dir = ROOT / "results/cv"
    out = ROOT / "results/cv_summary"
    out.mkdir(parents=True, exist_ok=True)
    B = int(cfg["inference"]["bootstrap_replicates"])
    pred = load_predictions(cv_dir)
    test, thr = attach_thresholds(pred)
    thr.to_csv(out / "validation_thresholds.csv", index=False)
    groups = pd.read_csv(cv_dir / "comparator_groups.csv").set_index("sample_id")
    from src.data.load import load_hero
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    unit_cols = {"p4_group_0.999": groups["group_P4_0p999"].to_numpy(),
                 "family": pd.factorize(hero["family"])[0]}

    protocols = sorted(test.protocol.unique(), key=lambda p: (p != "P1", p))
    all_rows = np.arange(len(hero["y"]))
    p3_rows = np.sort(test[test.protocol == "P3"].sample_id.unique())
    populations = {"all": all_rows, "p3": p3_rows}

    point_rows, rep_rows, contrast_rows = [], [], []
    for unit_name, units_all in unit_cols.items():
        rng = np.random.default_rng(int(cfg["inference"]["bootstrap_seed"]))
        for pop_name, rows in populations.items():
            W = unit_weights(units_all[rows], rng, B)
            prots = ["P1", "P3"] if pop_name == "p3" else [p for p in protocols if p != "P3"]
            for model in MODELS:
                cache = {p: arrays(test, p, model, rows) for p in prots}
                for rule in ("fixed", "validation"):
                    boot = {}
                    for p in prots:
                        est, per_rep = rep_mean(cache[p], None, rule)
                        b = rep_mean_batch(cache[p], W, rule)
                        boot[p] = b
                        row = {"unit": unit_name, "population": pop_name, "protocol": p,
                               "model": model, "threshold_rule": rule,
                               "n_rows": int(len(rows)),
                               "n_units": int(len(np.unique(units_all[rows]))),
                               "n_reps": len(per_rep)}
                        for j, m in enumerate(METRICS):
                            row[m] = est[m]
                            col = b[:, j][~np.isnan(b[:, j])]
                            row[f"{m}_lo"] = float(np.percentile(col, 2.5)) if len(col) else np.nan
                            row[f"{m}_hi"] = float(np.percentile(col, 97.5)) if len(col) else np.nan
                        point_rows.append(row)
                        if unit_name == "p4_group_0.999":
                            for r, v in enumerate(per_rep):
                                rep_rows.append({"population": pop_name, "protocol": p,
                                                 "model": model, "threshold_rule": rule,
                                                 "rep": r, **v})
                    for p in prots:
                        if p == "P1":
                            continue
                        for j, m in enumerate(METRICS):
                            a = next(r for r in point_rows[::-1] if r["protocol"] == "P1" and r["model"] == model
                                     and r["threshold_rule"] == rule and r["unit"] == unit_name
                                     and r["population"] == pop_name)[m]
                            c = next(r for r in point_rows[::-1] if r["protocol"] == p and r["model"] == model
                                     and r["threshold_rule"] == rule and r["unit"] == unit_name
                                     and r["population"] == pop_name)[m]
                            d = boot["P1"][:, j] - boot[p][:, j]
                            d = d[~np.isnan(d)]
                            if len(d) == 0:
                                lo = hi = pval = np.nan
                            else:
                                lo, hi = np.percentile(d, [2.5, 97.5])
                                pval = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1),
                                                        (np.sum(d >= 0) + 1) / (len(d) + 1)))
                            contrast_rows.append({
                                "unit": unit_name, "population": pop_name, "model": model,
                                "threshold_rule": rule, "metric": m,
                                "comparator": p, "p1": a, "comparator_value": c,
                                "diff_p1_minus_comparator": a - c,
                                "diff_lo": float(lo),
                                "diff_hi": float(hi),
                                "n_boot_defined": int(len(d)),
                                "p_boot": pval})
    points = pd.DataFrame(point_rows)
    contrasts = pd.DataFrame(contrast_rows)
    # Declared test family: macro-F1, balanced accuracy, and ROC-AUC contrasts
    # at the fixed threshold, P1 versus every other comparator, four models,
    # adjusted separately per metric and per resampling unit.
    contrasts["p_bh"] = np.nan
    complete = set(DECLARED) <= set(contrasts.comparator)
    if not complete:
        print("declared comparator family incomplete; no BH adjustment computed")
    for (unit, rule, m), g in contrasts.groupby(["unit", "threshold_rule", "metric"]):
        if m not in DECLARED_METRICS or not complete:
            continue
        keep = g[g.comparator.isin(DECLARED)]
        keep = keep[((keep.population == "all") & (keep.comparator != "P3"))
                    | ((keep.population == "p3") & (keep.comparator == "P3"))]
        assert len(keep) == len(DECLARED) * len(MODELS)
        contrasts.loc[keep.index, "p_bh"] = benjamini_hochberg(keep.p_boot.to_numpy())
    points.to_csv(out / "pooled_metrics.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(out / "pooled_metrics_by_rep.csv", index=False)
    contrasts.to_csv(out / "contrasts_vs_p1.csv", index=False)
    with open(out / "analysis_settings.json", "w") as f:
        json.dump({"bootstrap_replicates": B,
                   "bootstrap_seed": cfg["inference"]["bootstrap_seed"],
                   "units": list(unit_cols),
                   "populations": {k: int(len(v)) for k, v in populations.items()},
                   "threshold_rules": ["fixed", "validation"],
                   "bh_family": "per unit, threshold rule and metric: P1 versus each "
                                "other comparator for four models (all-row population; "
                                "P3 on its 877-row population)"}, f, indent=2)
    print(points[(points.unit == "p4_group_0.999") & (points.threshold_rule == "fixed")]
          [["population", "protocol", "model", "macro_f1", "macro_f1_lo", "macro_f1_hi",
            "roc_auc", "balanced_accuracy", "recall_free"]].round(3).to_string())


if __name__ == "__main__":
    main()
