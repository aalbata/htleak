"""Rebuild every results/summary/ table from the per-run artifacts on disk.
It can be re-run after adding or repeating runs and replaces the summary files
that src/run.py writes when it finishes. The per-design similarity
analysis is recomputed from split.json, predictions.parquet, and the raw
features."""
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load import load_hero, load_pt1721, graph_type_histogram  # noqa: E402
from src.eval.intervals import ci95_t, paired_effect, benjamini_hochberg  # noqa: E402
from src.eval.ranking import rank_models, kendall_between, inversions  # noqa: E402
from src.similarity.design_similarity import (max_train_similarity,  # noqa: E402
                                              spearman_sim_acc, duplicate_report)
from src.splits.protocols import p1_random  # noqa: E402

MODELS = ["logreg", "rf", "xgb", "mlp", "gcn", "gat", "meanpool_mlp"]
TAB_MODELS = ["logreg", "rf", "xgb", "mlp"]
GRAPH_MODELS = ["gcn", "gat", "meanpool_mlp"]
METRIC_COLS = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc",
               "pr_auc", "pr_auc_minority", "mcc"]
RUN_RE = re.compile(
    r"^(?P<stamp>\d{8}-\d{6})-(?P<dataset>hero|pt1721_ast|pt1721_dfg)-"
    r"(?P<model>" + "|".join(MODELS) + r")-(?P<key>P\d(?:-[a-z0-9_]+)?)-seed(?P<seed>\d+)$")


def scan_runs():
    rows = []
    for d in sorted((ROOT / "results").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "metrics.json").exists():
            continue
        met = json.load(open(d / "metrics.json"))
        key = m["key"]
        protocol = key.split("-")[0]
        fold = key.split("-", 1)[1] if "-" in key else ""
        rows.append({"dataset": m["dataset"], "model": m["model"],
                     "protocol": protocol, "fold": fold, "seed": int(m["seed"]),
                     "run_id": d.name,
                     **{k: met[k] for k in ["n_test", "n_pos"] + METRIC_COLS
                        if k in met},
                     "single_class_test": met.get("single_class_test")})
    df = pd.DataFrame(rows)
    dup = df.duplicated(subset=["dataset", "model", "protocol", "fold", "seed"])
    assert not dup.any(), f"duplicate runs found: {df[dup].run_id.tolist()[:5]}"
    return df.sort_values(["dataset", "model", "protocol", "fold", "seed"])


def rq4_from_artifacts(cfg):
    """Recompute (max similarity to train, per-design accuracy) for every P2 run."""
    feats = {}
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    feats["hero"] = (hero["X"], hero["design_id"])
    for name in ["pt1721_ast", "pt1721_dfg"]:
        ds = load_pt1721(ROOT / cfg["data"]["extracted"][name], name)
        feats[name] = (graph_type_histogram(ds["graphs"], ds["vocab"]), ds["design_id"])
    records = []
    for d in sorted((ROOT / "results").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or m["key"] != "P2" or not (d / "metrics.json").exists():
            continue
        X, design = feats[m["dataset"]]
        split = json.load(open(d / "split.json"))
        tr = np.array(split["train_idx"], dtype=int)
        pred = pd.read_parquet(d / "predictions.parquet")
        te = pred["sample_id"].to_numpy(dtype=int)
        # median-impute + standardize on train only, as in modelling
        med = np.nanmedian(X[tr], axis=0)
        Xf = np.where(np.isnan(X), med, X)
        mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9
        Xs = (Xf - mu) / sd
        sims = max_train_similarity(np.vstack([Xs[tr], Xs[te]]),
                                    np.arange(len(tr)), len(tr) + np.arange(len(te)))
        d_te = design[te]
        correct = (pred["y_true"].to_numpy() == pred["y_pred"].to_numpy())
        for dsg in np.unique(d_te):
            mask = d_te == dsg
            records.append({"dataset": m["dataset"], "model": m["model"],
                            "seed": int(m["seed"]), "design_id": dsg,
                            "max_sim_to_train": float(sims[mask].max()),
                            "accuracy": float(correct[mask].mean()),
                            "n_rows": int(mask.sum())})
    return pd.DataFrame(records)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    prim = cfg["metrics"]["primary"]
    seeds = cfg["seeds"]
    summary = ROOT / "results/summary"
    summary.mkdir(parents=True, exist_ok=True)

    pr = scan_runs()
    pr.to_csv(summary / "per_run.csv", index=False)

    agg_rows = []
    for (dsn, mn, prot), grp in pr.groupby(["dataset", "model", "protocol"]):
        row = {"dataset": dsn, "model": mn, "protocol": prot, "n_runs": len(grp)}
        for c in METRIC_COLS:
            mean, ci, n = ci95_t(grp[c].to_numpy())
            row[f"{c}_mean"], row[f"{c}_ci95"] = mean, ci
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(summary / "aggregated.csv", index=False)

    def seed_means(dsn, mn, prot):
        g = pr[(pr.dataset == dsn) & (pr.model == mn) & (pr.protocol == prot)]
        return g.groupby("seed")[prim].mean().reindex(seeds).to_numpy()

    for prot_b, fname in (("P2", "rq1_effects.csv"), ("P3", "rq2_effects.csv")):
        rows = []
        for dsn in pr.dataset.unique():
            models = TAB_MODELS if dsn == "hero" else GRAPH_MODELS
            for mn in models:
                a, b = seed_means(dsn, mn, "P1"), seed_means(dsn, mn, prot_b)
                eff = paired_effect(a, b)
                rows.append({"dataset": dsn, "model": mn, "metric": prim,
                             "protocol_pair": f"P1-{prot_b}",
                             "mean_P1": float(np.nanmean(a)),
                             f"mean_{prot_b}": float(np.nanmean(b)),
                             "diff_pp": eff["mean_diff"] * 100,
                             "ci95_pp": eff["ci95"] * 100,
                             "cohens_d": eff["cohens_d"], "p_raw": eff["p"],
                             "n_pairs": eff["n"]})
        df = pd.DataFrame(rows)
        ok = ~df["p_raw"].isna()
        df.loc[ok, "p_bh"] = benjamini_hochberg(df.loc[ok, "p_raw"].to_numpy())
        df.to_csv(summary / fname, index=False)

    rows, tau_rows = [], []
    for dsn in pr.dataset.unique():
        means, cis = {}, {}
        for prot in ["P1", "P2", "P3"]:
            g = agg[(agg.dataset == dsn) & (agg.protocol == prot)]
            means[prot] = dict(zip(g.model, g[f"{prim}_mean"]))
            cis[prot] = dict(zip(g.model, g[f"{prim}_ci95"]))
        for prot in means:
            for r, m in enumerate(rank_models(means[prot]), 1):
                rows.append({"dataset": dsn, "protocol": prot, "model": m,
                             "rank": r, f"{prim}_mean": means[prot][m]})
        for pa, pb in (("P1", "P2"), ("P1", "P3"), ("P2", "P3")):
            tau, p, _ = kendall_between(means[pa], means[pb])
            inv = inversions(means[pa], cis[pa], means[pb], cis[pb])
            tau_rows.append({"dataset": dsn, "protocols": f"{pa}-{pb}",
                             "kendall_tau": tau, "p": p,
                             "n_inversions": len(inv),
                             "inversions": json.dumps(inv)})
    pd.DataFrame(rows).to_csv(summary / "rq3_rankings.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(summary / "rq3_tau.csv", index=False)

    rq4 = rq4_from_artifacts(cfg)
    rq4.to_csv(summary / "rq4_perdesign.csv", index=False)
    rows = []
    for (dsn, mn), grp in rq4.groupby(["dataset", "model"]):
        rho, p, n = spearman_sim_acc(list(zip(grp.max_sim_to_train, grp.accuracy)))
        rows.append({"dataset": dsn, "model": mn, "spearman_rho": rho,
                     "p_raw": p, "n": n})
    df = pd.DataFrame(rows)
    ok = ~df["p_raw"].isna()
    if ok.any():
        df.loc[ok, "p_bh"] = benjamini_hochberg(df.loc[ok, "p_raw"].to_numpy())
    df.to_csv(summary / "rq4_similarity.csv", index=False)

    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    p1 = p1_random(hero["y"], seeds[0], cfg["splits"]["test_frac"],
                   cfg["splits"]["val_frac"])
    dup = duplicate_report(np.nan_to_num(hero["X"], nan=-1.0), tr=p1[0], te=p1[2],
                           near=cfg["metrics"]["duplicate_cosine_near"])
    json.dump(dup, open(summary / "duplicates_hero.json", "w"), indent=1)

    print(f"{len(pr)} runs aggregated; summary tables written")


if __name__ == "__main__":
    main()
