"""Independent release: the RISC-V and Web3 hardware-Trojan dataset of
Hayashi and Ruggiero (Zenodo record 11035341, CC BY 4.0).

The 319 Verilog files comprise 29 Trojan-free modules from three projects
(RISC-V core, Bitcoin miner, crypto wallet) and ten Trojan variants of each.
The release is downloaded at run time, verified by SHA-256, and analysed with
the same comparators, models, pooled out-of-fold design, and group bootstrap
as HERO. Family = module name (the two SHA-256 modules shared verbatim by the
miner and wallet projects form one family each).

Stages (all outputs in results/independent/):
  acquire    download and verify the three archives
  census     duplicates, near duplicates, label structure
  cv         repeated K-fold runs for P1, PX, P4 (0.999) and P3 (families)
  analysis   pooled metrics, family-bootstrap intervals, contrasts with P1
  siblings   class-wise recall, same-family modules of either label in the
             training pool of each test module, and one worked example
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analysis.cv_analysis import (  # noqa: E402
    METRICS, attach_thresholds, rep_mean, rep_mean_batch, unit_weights)
from src.audit.clustering import (  # noqa: E402
    assert_cluster_disjoint, assert_similarity_disjoint, max_cross_similarity)
from src.audit.groups import exact_duplicate_groups, p4_groups  # noqa: E402
from src.audit.representations import cosine_matrix, representation  # noqa: E402
from src.eval.floors import all_infected_floor  # noqa: E402
from src.eval.intervals import benjamini_hochberg  # noqa: E402
from src.independent.rtl_features import FEATURE_NAMES, features, masked_tokens  # noqa: E402
from src.models.tabular import fit_predict, preprocess  # noqa: E402
from src.run_cv import inner_split, outer_folds  # noqa: E402

MODELS = ["logreg", "rf", "xgb", "mlp"]
OUT = ROOT / "results/independent"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def acquire(cfg):
    spec = cfg["independent"]
    raw = ROOT / spec["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    for f in spec["files"]:
        dest = raw / f["name"]
        if not dest.exists():
            print(f"downloading {f['url']}")
            urllib.request.urlretrieve(f["url"], dest)
        actual = sha256(dest)
        if actual != f["sha256"]:
            dest.unlink()
            raise SystemExit(f"checksum mismatch for {f['name']}: {actual}")
        with zipfile.ZipFile(dest) as z:
            z.extractall(raw / "extracted")
        print(f"{f['name']}: verified {actual}")


def load(cfg):
    base = ROOT / cfg["independent"]["raw_dir"] / "extracted"
    rows = []
    for path in sorted(base.rglob("*.v")):
        project = path.parent.name.split("_")[0]
        stem = path.stem
        m = re.match(r"^(.*)_T(\d)$", stem)
        module = m.group(1) if m else stem
        text = path.read_text(encoding="utf-8", errors="replace")
        rows.append({
            "file": f"{project}/{path.name}", "project": project, "module": module,
            "variant": f"T{m.group(2)}" if m else "golden", "label": 1 if m else 0,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "masked_sha256": hashlib.sha256(" ".join(masked_tokens(text)).encode()).hexdigest(),
            "features": features(text)})
    df = pd.DataFrame(rows)
    X = np.vstack(df.pop("features").to_numpy())
    data = {"X": X, "y": df.label.to_numpy(), "design_id": df.file.to_numpy(),
            "family": df.module.str.lower().to_numpy(), "meta": df}
    return data


def census(data, S, thr):
    y, fam, meta = data["y"], data["family"], data["meta"]
    out = {"n_files": int(len(y)), "n_free": int((y == 0).sum()),
           "n_infected": int((y == 1).sum()), "n_projects": int(meta.project.nunique()),
           "n_families": int(len(set(fam))), "n_features": int(data["X"].shape[1])}
    out["byte_identical_files"] = int(len(meta) - meta.sha256.nunique())
    out["byte_identical_groups"] = int((meta.sha256.value_counts() > 1).sum())
    _, inv, cnt = np.unique(data["X"], axis=0, return_inverse=True, return_counts=True)
    out["distinct_feature_vectors"] = int(len(cnt))
    out["exact_feature_duplicate_pairs"] = int(sum(c * (c - 1) // 2 for c in cnt))
    inv = inv.ravel()
    mixed = 0
    for g in np.where(cnt > 1)[0]:
        lab = y[inv == g]
        mixed += int((lab == 0).sum() * (lab == 1).sum())
    out["exact_feature_duplicate_pairs_mixed_label"] = mixed
    out["free_rows_feature_identical_to_an_infected_row"] = int(sum(
        ((inv == inv[i]) & (y == 1)).any() for i in np.where(y == 0)[0]))
    iu = np.triu_indices(len(y), 1)
    out["near_pairs_at_threshold"] = int((S[iu] >= thr).sum())
    neighbours = []
    for i in np.where(y == 0)[0]:
        s = S[i].copy()
        s[i] = -np.inf
        j = int(np.argmax(s))
        neighbours.append({"label": int(y[j]), "same_family": bool(fam[j] == fam[i]),
                           "similarity": float(s[j])})
    nb = pd.DataFrame(neighbours)
    out["free_nn_infected_same_family"] = int((nb.label.eq(1) & nb.same_family).sum())
    # Name check: the Trojan-free module nearest to each Trojan variant should
    # be the module the variant is named after.
    free = np.where(y == 0)[0]
    infected = np.where(y == 1)[0]
    nearest_free = free[np.argmax(S[np.ix_(infected, free)], axis=1)]
    out["variants_nearest_free_module_is_own"] = int((fam[nearest_free] == fam[infected]).sum())
    out["free_nn_median_similarity"] = float(nb.similarity.median())
    out["floor"] = all_infected_floor(y)
    return out


def comparator_groups(data, S, thr):
    return {"P1": None, "PX": exact_duplicate_groups(data["X"], data["design_id"]),
            "P4_0p999": p4_groups(S, thr, data["design_id"]), "P3": None}


def run_cv(cfg, data, S, thr):
    y, fam = data["y"], data["family"]
    groups = comparator_groups(data, S, thr)
    families = sorted(set(fam))
    design_groups = pd.factorize(data["design_id"])[0]
    preds, runs = [], []
    for protocol, g in groups.items():
        for rep in cfg["cv"]["repetitions"]:
            folds = outer_folds(protocol, y, g, fam, families, rep, cfg["cv"]["outer_folds"])
            tested = np.concatenate([te for _, te, _ in folds])
            assert len(tested) == len(np.unique(tested))
            inner_groups = design_groups if protocol == "P3" else g
            for pool, te, fold in folds:
                tr, va, _ = inner_split(pool, y, inner_groups, rep, cfg["cv"]["inner_folds"])
                if g is not None:
                    assert_cluster_disjoint(g, tr, va, te)
                if protocol == "P4_0p999":
                    assert_similarity_disjoint(S, thr, tr, va, te)
                if protocol == "P3":
                    assert fold not in set(fam[tr]) | set(fam[va])
                Xtr, Xva, Xte, _ = preprocess(data["X"], tr, va, te)
                for model in MODELS:
                    mcfg = cfg["models"]["tabular"][model]
                    p_te, p_va, extras = fit_predict(model, mcfg["grid"], mcfg["fixed"],
                                                     Xtr, y[tr], Xva, y[va], Xte, rep)
                    for part, idx, p in (("test", te, p_te), ("val", va, p_va)):
                        preds.append(pd.DataFrame({
                            "protocol": protocol, "model": model, "rep": rep, "fold": fold,
                            "part": part, "sample_id": idx, "y_true": y[idx],
                            "y_prob": np.asarray(p, float)}))
                    runs.append({"protocol": protocol, "model": model, "rep": rep,
                                 "fold": fold, "n_train": len(tr), "n_val": len(va),
                                 "n_test": len(te),
                                 "max_similarity_train_test": max_cross_similarity(S, tr, te),
                                 "chosen_config": json.dumps(extras["chosen_config"],
                                                             sort_keys=True)})
            print(f"{protocol} rep{rep} done", flush=True)
    pd.concat(preds, ignore_index=True).to_parquet(OUT / "predictions.parquet", index=False)
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame({"sample_id": np.arange(len(y)),
                  **{f"group_{p}": v for p, v in groups.items() if v is not None}}
                 ).to_csv(OUT / "comparator_groups.csv", index=False)


def contamination(cfg, data, S, thr):
    y, fam = data["y"], data["family"]
    groups = comparator_groups(data, S, thr)
    rows = []
    for protocol, g in groups.items():
        for rep in cfg["cv"]["repetitions"]:
            folds = outer_folds(protocol, y, g, fam, sorted(set(fam)), rep,
                                cfg["cv"]["outer_folds"])
            maxsim = np.concatenate([S[np.ix_(te, pool)].max(axis=1) for pool, te, _ in folds])
            rows.append({"protocol": protocol, "rep": rep,
                         "share_ge_0.99": float((maxsim >= 0.99).mean()),
                         "share_ge_0.999": float((maxsim >= 0.999).mean())})
    df = pd.DataFrame(rows)
    df.groupby("protocol").mean(numeric_only=True).drop(columns="rep").reset_index().to_csv(
        OUT / "contamination_summary.csv", index=False)


def analysis(cfg, data):
    B = int(cfg["inference"]["bootstrap_replicates"])
    pred = pd.read_parquet(OUT / "predictions.parquet")
    test, _ = attach_thresholds(pred)
    rows_all = np.arange(len(data["y"]))
    units = pd.factorize(data["family"])[0]
    rng = np.random.default_rng(int(cfg["inference"]["bootstrap_seed"]))
    W = unit_weights(units, rng, B)
    points, contrasts = [], []
    for model in MODELS:
        cache = {}
        for p in ["P1", "PX", "P4_0p999", "P3"]:
            g = test[(test.protocol == p) & (test.model == model)]
            cache[p] = [(h.set_index("sample_id").loc[rows_all].y_true.to_numpy(),
                         h.set_index("sample_id").loc[rows_all].y_prob.to_numpy(),
                         h.set_index("sample_id").loc[rows_all].yhat_fixed.to_numpy(),
                         h.set_index("sample_id").loc[rows_all].yhat_val.to_numpy())
                        for _, h in g.groupby("rep")]
        for rule in ("fixed", "validation"):
            boot = {}
            for p, arrs in cache.items():
                est, _ = rep_mean(arrs, None, rule)
                b = rep_mean_batch(arrs, W, rule)
                boot[p] = b
                row = {"protocol": p, "model": model, "threshold_rule": rule,
                       "n_rows": len(rows_all), "n_units": int(units.max() + 1)}
                for j, m in enumerate(METRICS):
                    col = b[:, j][~np.isnan(b[:, j])]
                    row[m] = est[m]
                    row[f"{m}_lo"] = float(np.percentile(col, 2.5)) if len(col) else np.nan
                    row[f"{m}_hi"] = float(np.percentile(col, 97.5)) if len(col) else np.nan
                points.append(row)
            for p in ["PX", "P4_0p999", "P3"]:
                for j, m in enumerate(METRICS):
                    d = boot["P1"][:, j] - boot[p][:, j]
                    d = d[~np.isnan(d)]
                    a = next(r for r in points if r["protocol"] == "P1" and r["model"] == model
                             and r["threshold_rule"] == rule)[m]
                    c = next(r for r in points if r["protocol"] == p and r["model"] == model
                             and r["threshold_rule"] == rule)[m]
                    pv = (min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1),
                                           (np.sum(d >= 0) + 1) / (len(d) + 1)))
                          if len(d) else np.nan)
                    contrasts.append({"model": model, "threshold_rule": rule, "metric": m,
                                      "comparator": p, "p1": a, "comparator_value": c,
                                      "diff_p1_minus_comparator": a - c,
                                      "diff_lo": float(np.percentile(d, 2.5)) if len(d) else np.nan,
                                      "diff_hi": float(np.percentile(d, 97.5)) if len(d) else np.nan,
                                      "p_boot": pv})
    pts = pd.DataFrame(points)
    con = pd.DataFrame(contrasts)
    con["p_bh"] = np.nan
    for (rule, m), g in con.groupby(["threshold_rule", "metric"]):
        if m in ("macro_f1", "balanced_accuracy", "roc_auc"):
            con.loc[g.index, "p_bh"] = benjamini_hochberg(g.p_boot.to_numpy())
    pts.to_csv(OUT / "pooled_metrics.csv", index=False)
    con.to_csv(OUT / "contrasts_vs_p1.csv", index=False)
    print(pts[pts.threshold_rule == "fixed"][["protocol", "model", "macro_f1", "macro_f1_lo",
                                              "macro_f1_hi", "balanced_accuracy", "roc_auc",
                                              "recall_free"]].round(3).to_string())


def class_recall(pred):
    """Recall of each class at threshold 0.5, pooled within a repetition and
    averaged over repetitions."""
    test = pred[pred.part == "test"]
    test = test.assign(hat=(test.y_prob >= 0.5).astype(int))
    rows = []
    for (protocol, model), g in test.groupby(["protocol", "model"]):
        free, infected = [], []
        for _, r in g.groupby("rep"):
            free.append(float((r.hat[r.y_true == 0] == 0).mean()))
            infected.append(float((r.hat[r.y_true == 1] == 1).mean()))
        rows.append({"protocol": protocol, "model": model, "n_reps": len(free),
                     "recall_free": float(np.mean(free)),
                     "recall_infected": float(np.mean(infected))})
    return pd.DataFrame(rows)


def sibling_exposure(cfg, data, S, thr):
    """For every test module, comparator, and repetition, the modules of the
    same family in its training pool, by label and by similarity."""
    y, fam = data["y"], data["family"]
    groups = comparator_groups(data, S, thr)
    rows = []
    for protocol, g in groups.items():
        for rep in cfg["cv"]["repetitions"]:
            folds = outer_folds(protocol, y, g, fam, sorted(set(fam)), rep,
                                cfg["cv"]["outer_folds"])
            for pool, te, _ in folds:
                for i in te:
                    same = pool[fam[pool] == fam[i]]
                    near = same[S[i, same] >= thr]
                    j = pool[int(np.argmax(S[i, pool]))]
                    rows.append({
                        "protocol": protocol, "rep": rep, "sample_id": int(i),
                        "label": int(y[i]),
                        "pool_same_family_infected": int((y[same] == 1).sum()),
                        "pool_same_family_free": int((y[same] == 0).sum()),
                        "pool_same_family_infected_near": int((y[near] == 1).sum()),
                        "pool_same_family_free_near": int((y[near] == 0).sum()),
                        "nearest_pool_module_same_family": bool(fam[j] == fam[i]),
                        "nearest_pool_module_opposite_label": bool(y[j] != y[i])})
    return pd.DataFrame(rows)


def siblings(cfg, data, S, thr):
    y, fam, meta = data["y"], data["family"], data["meta"]
    pred = pd.read_parquet(OUT / "predictions.parquet")
    class_recall(pred).to_csv(OUT / "class_recall.csv", index=False)
    expo = sibling_exposure(cfg, data, S, thr)
    cols = [c for c in expo.columns if c.startswith(("pool_", "nearest_"))]
    summary = (expo.assign(**{c: expo[c].astype(float) for c in cols})
               .groupby(["protocol", "label"])[cols].mean().reset_index())
    summary.to_csv(OUT / "sibling_exposure.csv", index=False)

    test = pred[pred.part == "test"]
    test = test.assign(hat=(test.y_prob >= 0.5).astype(int))
    free = np.where(y == 0)[0]
    near_sib = {int(i): int(((fam == fam[i]) & (y == 1) & (S[i] >= thr)).sum()) for i in free}
    n_sib = {int(i): int(((fam == fam[i]) & (y == 1)).sum()) for i in free}
    fp = test[test.y_true == 0].groupby(["protocol", "model", "sample_id"]).agg(
        n_reps=("hat", "size"),
        predicted_free=("hat", lambda h: int((h == 0).sum()))).reset_index()
    fp["module"] = meta.module.to_numpy()[fp.sample_id]
    fp["project"] = meta.project.to_numpy()[fp.sample_id]
    fp["infected_siblings"] = fp.sample_id.map(n_sib)
    fp["infected_siblings_near"] = fp.sample_id.map(near_sib)
    fp.to_csv(OUT / "free_module_predictions.csv", index=False)

    # Worked example, chosen by a fixed rule: the Trojan-free module at the
    # median number of infected siblings at or above the similarity threshold;
    # among ties, the alphabetically first module name.
    values = pd.Series(near_sib)
    median = float(np.median(values.to_numpy()))
    tied = [int(i) for i in values.index if values[i] == median]
    assert tied, "no module at the median"
    chosen = min(tied, key=lambda i: (meta.module.iloc[i].lower(), meta.project.iloc[i]))
    family_rows = np.where(fam == fam[chosen])[0]
    variants = family_rows[y[family_rows] == 1]
    example = {
        "rule": "Trojan-free module at the median number of infected siblings at "
                "similarity >= threshold; ties broken by alphabetical module name",
        "median_infected_siblings_near": median,
        "module": meta.module.iloc[chosen], "project": meta.project.iloc[chosen],
        "file": meta.file.iloc[chosen],
        "infected_siblings": int(len(variants)),
        "infected_siblings_near": near_sib[chosen],
        "max_similarity_to_infected_sibling": float(S[chosen, variants].max()),
        "min_similarity_to_infected_sibling": float(S[chosen, variants].min()),
        "trojan_free_modules_in_family": int((y[family_rows] == 0).sum()),
        "by_comparator": {},
    }
    for protocol in ["P1", "PX", "P4_0p999", "P3"]:
        e = expo[(expo.protocol == protocol) & (expo.sample_id == chosen)]
        block = {"mean_infected_siblings_in_pool": float(e.pool_same_family_infected.mean()),
                 "mean_infected_siblings_near_in_pool":
                     float(e.pool_same_family_infected_near.mean()),
                 "models": {}}
        for model in MODELS:
            t = test[(test.protocol == protocol) & (test.model == model)]
            own = t[t.sample_id == chosen]
            var = t[t.sample_id.isin(variants)]
            block["models"][model] = {
                "repetitions": int(len(own)),
                "module_predicted_trojan_free": int((own.hat == 0).sum()),
                "variant_predictions": int(len(var)),
                "variants_predicted_infected": int((var.hat == 1).sum())}
        example["by_comparator"][protocol] = block
    with open(OUT / "sibling_example.json", "w") as f:
        json.dump(example, f, indent=2)
    print(summary.round(3).to_string())
    print(json.dumps({k: v for k, v in example.items() if k != "by_comparator"}, indent=1))


def main(stage):
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    OUT.mkdir(parents=True, exist_ok=True)
    if stage in ("all", "acquire"):
        acquire(cfg)
    if stage == "acquire":
        return
    data = load(cfg)
    S = cosine_matrix(representation(data["X"], "zscore"))
    thr = float(cfg["independent"]["threshold"])
    if stage in ("all", "census"):
        data["meta"].to_csv(OUT / "manifest.csv", index=False)
        with open(OUT / "feature_names.json", "w") as f:
            json.dump(FEATURE_NAMES, f, indent=1)
        with open(OUT / "census.json", "w") as f:
            json.dump(census(data, S, thr), f, indent=2)
        contamination(cfg, data, S, thr)
    if stage in ("all", "cv"):
        run_cv(cfg, data, S, thr)
    if stage in ("all", "analysis"):
        analysis(cfg, data)
    if stage in ("all", "siblings"):
        siblings(cfg, data, S, thr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "acquire", "census", "cv", "analysis", "siblings"])
    main(ap.parse_args().stage)
