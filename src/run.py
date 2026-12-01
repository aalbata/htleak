"""Orchestrator. Runs the full (dataset x model x protocol x seed/fold) matrix,
writing one artifact directory per run, then aggregates to
results/summary/ and writes the single-split summary tables (files rq1 to rq4:
P1-P2 and P1-P3 effects, rankings, and per-design similarity)."""
import argparse
import datetime
import json
import pathlib
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load import load_hero, load_pt1721  # noqa: E402
from src.splits.protocols import (p1_random, p2_grouped, p3_family,  # noqa: E402
                                  assert_design_disjoint, persist_split)
from src.models.tabular import preprocess, fit_predict  # noqa: E402
from src.models.graph import fit_predict_graph  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402
from src.eval.intervals import ci95_t, paired_effect, benjamini_hochberg  # noqa: E402
from src.eval.ranking import rank_models, kendall_between, inversions  # noqa: E402
from src.similarity.design_similarity import (max_train_similarity,  # noqa: E402
                                              per_design_accuracy, spearman_sim_acc,
                                              duplicate_report)
from src.data.load import graph_type_histogram  # noqa: E402

TAB_MODELS = ["logreg", "rf", "xgb", "mlp"]
GRAPH_MODELS = ["gcn", "gat", "meanpool_mlp"]


def env_record():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "not-a-git-repo"
    import torch, sklearn, xgboost, torch_geometric, scipy  # noqa
    return {"python": sys.version, "platform": platform.platform(),
            "cpu_only": True, "git_commit": commit,
            "packages": {"torch": torch.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__,
                         "xgboost": xgboost.__version__,
                         "torch_geometric": torch_geometric.__version__,
                         "scipy": scipy.__version__}}


def feature_row(X, i):
    return X[i]


def write_run(run_dir, cfg_all, env, split_rec, metrics, pred_df, extras,
              feature_names=None, val_df=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    if val_df is not None:
        val_df.to_parquet(run_dir / "val_predictions.parquet", index=False)
    shutil.copy(ROOT / "configs/base.yaml", run_dir / "config.yaml")
    json.dump(env, open(run_dir / "env.json", "w"), indent=1)
    json.dump(split_rec, open(run_dir / "split.json", "w"))
    json.dump(metrics, open(run_dir / "metrics.json", "w"), indent=1)
    pred_df.to_parquet(run_dir / "predictions.parquet", index=False)
    if "embeddings_te" in extras:
        np.savez_compressed(run_dir / "embeddings.npz",
                            emb=extras["embeddings_te"],
                            y_true=pred_df["y_true"].to_numpy())
    if "importances" in extras and feature_names is not None:
        json.dump(dict(zip(feature_names, extras["importances"])),
                  open(run_dir / "importances.json", "w"), indent=1)
    if "curve" in extras:
        pd.DataFrame(extras["curve"], columns=["epoch", "train_loss", "val_loss",
                                               "val_metric"]).to_csv(
            run_dir / "curve.csv", index=False)
    json.dump({"train_seconds": extras.get("train_seconds"),
               "infer_seconds": extras.get("infer_seconds"),
               "chosen_config": extras.get("chosen_config"),
               "val_macro_f1": extras.get("val_macro_f1")},
              open(run_dir / "timing.json", "w"), indent=1)


def one_tabular_run(ds, model_name, protocol, seed, split, cfg, env, stamp,
                    fold_tag=""):
    tr, va, te = split
    assert len(set(tr) & set(te)) == 0 and len(set(tr) & set(va)) == 0
    Xtr, Xva, Xte, prep = preprocess(ds["X"], tr, va, te)
    mcfg = cfg["models"]["tabular"][model_name]
    prob_te, prob_va, extras = fit_predict(model_name, mcfg["grid"], mcfg["fixed"],
                                           Xtr, ds["y"][tr], Xva, ds["y"][va], Xte, seed)
    m = compute_metrics(ds["y"][te], prob_te, cfg["metrics"]["threshold"])
    pred = pd.DataFrame({"sample_id": te, "design_id": ds["design_id"][te],
                         "y_true": ds["y"][te], "y_prob": prob_te,
                         "y_pred": (prob_te >= cfg["metrics"]["threshold"]).astype(int)})
    tag = f"{stamp}-{ds['name']}-{model_name}-{protocol}{fold_tag}-seed{seed}"
    split_rec = {"protocol": protocol, "seed": seed, "fold": fold_tag,
                 "train_idx": np.asarray(tr).tolist(),
                 "val_idx": np.asarray(va).tolist(),
                 "test_idx": np.asarray(te).tolist()}
    val = pd.DataFrame({"sample_id": va, "y_true": ds["y"][va], "y_prob": prob_va})
    write_run(ROOT / "results" / tag, cfg, env, split_rec, m, pred, extras,
              ds["feature_names"], val_df=val)
    row = {"dataset": ds["name"], "model": model_name, "protocol": protocol,
           "fold": fold_tag.lstrip("-"), "seed": seed, "run_id": tag, **{
               k: v for k, v in m.items() if k != "confusion_matrix"}}
    return row, (te, prob_te)


def main(quick=False):
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    env = env_record()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    seeds = cfg["seeds"][:2] if quick else cfg["seeds"]

    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    ast = load_pt1721(ROOT / cfg["data"]["extracted"]["pt1721_ast"], "pt1721_ast")
    dfg = load_pt1721(ROOT / cfg["data"]["extracted"]["pt1721_dfg"], "pt1721_dfg")

    per_run, rq4_records = [], []
    man = ROOT / "data/manifests"
    man.mkdir(parents=True, exist_ok=True)

    # ---------- HERO ----------
    fam_counts = pd.Series(hero["family"]).value_counts()
    hero_p3_fams = sorted(fam_counts[fam_counts >= cfg["splits"]["p3_min_family_rows_hero"]].index)
    json.dump({"held_out_families": hero_p3_fams,
               "never_held_out": sorted(fam_counts[fam_counts < cfg["splits"]["p3_min_family_rows_hero"]].index)},
              open(man / "hero_p3_families.json", "w"), indent=1)

    for seed in seeds:
        p1 = p1_random(hero["y"], seed, cfg["splits"]["test_frac"], cfg["splits"]["val_frac"])
        persist_split(man / f"split_hero_P1_seed{seed}.json", "P1", seed, *p1, hero["design_id"])
        p2 = p2_grouped(hero["y"], hero["design_id"], seed,
                        cfg["splits"]["p2_outer_folds"], cfg["splits"]["p2_inner_folds"])
        persist_split(man / f"split_hero_P2_seed{seed}.json", "P2", seed, *p2, hero["design_id"])
        for mname in TAB_MODELS:
            row, _ = one_tabular_run(hero, mname, "P1", seed, p1, cfg, env, stamp)
            per_run.append(row)
            row, (te, prob) = one_tabular_run(hero, mname, "P2", seed, p2, cfg, env, stamp)
            per_run.append(row)
            # Per-design similarity under P2, on train-standardized features
            Xtr_, Xva_, Xte_, _ = preprocess(hero["X"], *p2)
            sims = max_train_similarity(np.vstack([Xtr_, Xte_]),
                                        np.arange(len(Xtr_)),
                                        len(Xtr_) + np.arange(len(Xte_)))
            yhat = (prob >= cfg["metrics"]["threshold"]).astype(int)
            d_te = hero["design_id"][te]
            for d in np.unique(d_te):
                mask = d_te == d
                rq4_records.append({"dataset": "hero", "model": mname, "seed": seed,
                                    "design_id": d,
                                    "max_sim_to_train": float(sims[mask].max()),
                                    "accuracy": float((hero["y"][te][mask] == yhat[mask]).mean()),
                                    "n_rows": int(mask.sum())})
        if quick:
            break

    for fam in hero_p3_fams:
        for seed2 in seeds:
            p3 = p3_family(hero["y"], hero["design_id"], hero["family"], fam, seed2,
                           cfg["splits"]["p2_inner_folds"])
            persist_split(man / f"split_hero_P3_{fam}_seed{seed2}.json", "P3", seed2,
                          *p3, hero["design_id"], extra={"held_out_family": fam})
            for mname in TAB_MODELS:
                row, _ = one_tabular_run(hero, mname, "P3", seed2, p3, cfg, env,
                                         stamp, fold_tag=f"-{fam}")
                per_run.append(row)

    # ---------- PT1721 (AST + DFG) ----------
    for ds in (ast, dfg):
        vocab = ds["vocab"]
        H = graph_type_histogram(ds["graphs"], vocab)
        for seed in seeds:
            p1 = p1_random(ds["y"], seed, cfg["splits"]["test_frac"], cfg["splits"]["val_frac"])
            persist_split(man / f"split_{ds['name']}_P1_seed{seed}.json", "P1", seed, *p1, ds["design_id"])
            p2 = p2_grouped(ds["y"], ds["design_id"], seed, 5, 4)
            persist_split(man / f"split_{ds['name']}_P2_seed{seed}.json", "P2", seed, *p2, ds["design_id"])
            splits = {"P1": p1, "P2": p2}
            for fam in cfg["splits"]["p3_families_pt1721"]:
                splits[f"P3-{fam}"] = p3_family(ds["y"], ds["design_id"], ds["family"],
                                                fam, seed, 4)
                persist_split(man / f"split_{ds['name']}_P3_{fam}_seed{seed}.json", "P3",
                              seed, *splits[f"P3-{fam}"], ds["design_id"],
                              extra={"held_out_family": fam})
            for key, split in splits.items():
                protocol = key.split("-")[0]
                fold_tag = ("-" + key.split("-", 1)[1]) if "-" in key else ""
                tr, va, te = split
                for mname in GRAPH_MODELS:
                    gcfg = cfg["models"]["graph"][mname]
                    prob_te, prob_va, extras = fit_predict_graph(
                        mname, gcfg["grid"], gcfg["fixed"], ds["graphs"], ds["y"],
                        tr, va, te, vocab, seed)
                    m = compute_metrics(ds["y"][te], prob_te, cfg["metrics"]["threshold"])
                    pred = pd.DataFrame({"sample_id": te, "design_id": ds["design_id"][te],
                                         "y_true": ds["y"][te], "y_prob": prob_te,
                                         "y_pred": (prob_te >= 0.5).astype(int)})
                    tag = f"{stamp}-{ds['name']}-{mname}-{key}-seed{seed}"
                    split_rec = {"protocol": protocol, "seed": seed, "fold": fold_tag,
                                 "train_idx": np.asarray(tr).tolist(),
                                 "val_idx": np.asarray(va).tolist(),
                                 "test_idx": np.asarray(te).tolist()}
                    val = pd.DataFrame({"sample_id": va, "y_true": ds["y"][va],
                                        "y_prob": prob_va})
                    write_run(ROOT / "results" / tag, cfg, env, split_rec, m, pred, extras,
                              val_df=val)
                    per_run.append({"dataset": ds["name"], "model": mname,
                                    "protocol": protocol, "fold": fold_tag.lstrip("-"),
                                    "seed": seed, "run_id": tag,
                                    **{k: v for k, v in m.items() if k != "confusion_matrix"}})
                    if protocol == "P2":
                        mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-9
                        Hn = (H - mu) / sd
                        sims = max_train_similarity(np.vstack([Hn[tr], Hn[te]]),
                                                    np.arange(len(tr)),
                                                    len(tr) + np.arange(len(te)))
                        yhat = (prob_te >= 0.5).astype(int)
                        for j, i_te in enumerate(te):
                            rq4_records.append({"dataset": ds["name"], "model": mname,
                                                "seed": seed,
                                                "design_id": ds["design_id"][i_te],
                                                "max_sim_to_train": float(sims[j]),
                                                "accuracy": float(ds["y"][i_te] == yhat[j]),
                                                "n_rows": 1})
        if quick:
            break

    # ---------- summaries ----------
    summary = ROOT / "results/summary"
    summary.mkdir(parents=True, exist_ok=True)
    pr = pd.DataFrame(per_run).drop(columns=["_rq4"], errors="ignore")
    pr.to_csv(summary / "per_run.csv", index=False)

    metrics_cols = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc", "pr_auc_minority", "mcc"]
    agg_rows = []
    for (dsn, mn, prot), grp in pr.groupby(["dataset", "model", "protocol"]):
        row = {"dataset": dsn, "model": mn, "protocol": prot, "n_runs": len(grp)}
        for c in metrics_cols:
            mean, ci, n = ci95_t(grp[c].to_numpy())
            row[f"{c}_mean"], row[f"{c}_ci95"] = mean, ci
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(summary / "aggregated.csv", index=False)

    # Paired single-split effects, P1 minus P2 and P1 minus P3
    prim = cfg["metrics"]["primary"]
    def seed_means(dsn, mn, prot):
        g = pr[(pr.dataset == dsn) & (pr.model == mn) & (pr.protocol == prot)]
        return g.groupby("seed")[prim].mean().reindex(seeds).to_numpy()

    for rq, prot_b, fname in (("RQ1", "P2", "rq1_effects.csv"),
                              ("RQ2", "P3", "rq2_effects.csv")):
        rows = []
        for dsn in pr.dataset.unique():
            models = TAB_MODELS if dsn == "hero" else GRAPH_MODELS
            for mn in models:
                a = seed_means(dsn, mn, "P1")
                b = seed_means(dsn, mn, prot_b)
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

    # Model rankings and Kendall's tau
    rows, tau_rows = [], []
    for dsn in pr.dataset.unique():
        means, cis = {}, {}
        for prot in ["P1", "P2", "P3"]:
            g = agg[(agg.dataset == dsn) & (agg.protocol == prot)]
            means[prot] = dict(zip(g.model, g[f"{prim}_mean"]))
            cis[prot] = dict(zip(g.model, g[f"{prim}_ci95"]))
        for prot in means:
            for r, m in enumerate(rank_models(means[prot]), 1):
                rows.append({"dataset": dsn, "protocol": prot, "model": m, "rank": r,
                             f"{prim}_mean": means[prot][m]})
        for pa, pb in (("P1", "P2"), ("P1", "P3"), ("P2", "P3")):
            tau, p, _ = kendall_between(means[pa], means[pb])
            inv = inversions(means[pa], cis[pa], means[pb], cis[pb])
            tau_rows.append({"dataset": dsn, "protocols": f"{pa}-{pb}",
                             "kendall_tau": tau, "p": p,
                             "n_inversions": len(inv),
                             "inversions": json.dumps(inv)})
    pd.DataFrame(rows).to_csv(summary / "rq3_rankings.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(summary / "rq3_tau.csv", index=False)

    # Per-design similarity and accuracy
    rq4 = pd.DataFrame(rq4_records)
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

    # Duplicate report on HERO under one P1 split
    p1 = p1_random(hero["y"], seeds[0], cfg["splits"]["test_frac"], cfg["splits"]["val_frac"])
    dup = duplicate_report(np.nan_to_num(hero["X"], nan=np.nanmedian(hero["X"])),
                           tr=p1[0], te=p1[2], near=cfg["metrics"]["duplicate_cosine_near"])
    json.dump(dup, open(summary / "duplicates_hero.json", "w"), indent=1)

    print(f"runs: {len(pr)}  summary written to {summary}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, hero seed-0 only")
    main(**vars(ap.parse_args()))
