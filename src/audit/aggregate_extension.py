"""Rebuild all P4/deduplication summaries and table fragments from artifacts."""
from __future__ import annotations

import datetime
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import sha256_file  # noqa: E402
from src.eval.intervals import (  # noqa: E402
    benjamini_hochberg,
    ci95_t,
    paired_effect,
)

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "roc_auc",
    "pr_auc",
    "pr_auc_minority",
    "mcc",
]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def scan_and_verify():
    rows = []
    trace_rows = []
    base = ROOT / "results/extension_runs"
    for run_dir in sorted(base.glob("*")):
        if not run_dir.is_dir() or not (run_dir / "trace.json").exists():
            continue
        exp = load_json(run_dir / "experiment.json")
        metrics = load_json(run_dir / "metrics.json")
        timing = load_json(run_dir / "timing.json")
        split = load_json(run_dir / "split.json")
        trace = load_json(run_dir / "trace.json")
        for name, expected in trace["artifact_sha256"].items():
            observed = sha256_file(run_dir / name)
            if observed != expected:
                raise AssertionError(
                    f"artifact hash mismatch: {run_dir.name}/{name}"
                )
            trace_rows.append(
                {
                    "run_id": run_dir.name,
                    "artifact": name,
                    "sha256": observed,
                }
            )
        rows.append(
            {
                "run_id": run_dir.name,
                "study": exp["study"],
                "model": exp["model"],
                "seed": int(exp["seed"]),
                "protocol": exp["protocol"],
                "threshold": float(exp["threshold"]),
                "arm": exp.get("arm"),
                "fraction": exp.get("fraction"),
                "control_rep": exp.get("control_rep"),
                "wall_seconds": timing["wall_seconds"],
                "chosen_config": json.dumps(
                    timing["chosen_config"], sort_keys=True
                ),
                "n_train": len(split["train_idx"]),
                "n_val": len(split["val_idx"]),
                "n_test": len(split["test_idx"]),
                "remaining_near_pairs_train_test": split.get(
                    "remaining_near_pairs_train_test"
                ),
                "test_rows_with_near_neighbor_remaining": split.get(
                    "test_rows_with_near_neighbor_remaining"
                ),
                "max_similarity_train_test": split.get(
                    "max_similarity_train_test"
                ),
                "jaccard_with_targeted_removal": split.get(
                    "jaccard_with_targeted_removal"
                ),
                "train_idx_json": json.dumps(split["train_idx"]),
                **{metric: metrics.get(metric) for metric in METRICS},
            }
        )
    if not rows:
        raise RuntimeError("no completed extension runs found")
    return pd.DataFrame(rows), pd.DataFrame(trace_rows)


def aggregate_seed_means(df, group_cols):
    seed = (
        df.groupby(group_cols + ["seed"], dropna=False)[METRICS]
        .mean()
        .reset_index()
    )
    rows = []
    for key, grp in seed.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n_seeds"] = int(grp.seed.nunique())
        for metric in METRICS:
            mean, ci, _ = ci95_t(grp[metric].to_numpy())
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return seed, pd.DataFrame(rows)


def paired_table(seed_a, seed_b, keys, metrics, label_a, label_b):
    rows = []
    for key, a in seed_a.groupby(keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        selector = np.ones(len(seed_b), dtype=bool)
        for col, value in zip(keys, key):
            selector &= seed_b[col].eq(value).to_numpy()
        b = seed_b[selector]
        joined = a.merge(b, on="seed", suffixes=("_a", "_b"))
        for metric in metrics:
            eff = paired_effect(
                joined[f"{metric}_a"].to_numpy(),
                joined[f"{metric}_b"].to_numpy(),
            )
            row = dict(zip(keys, key))
            row.update(
                {
                    "metric": metric,
                    f"mean_{label_a}": float(
                        joined[f"{metric}_a"].mean()
                    ),
                    f"mean_{label_b}": float(
                        joined[f"{metric}_b"].mean()
                    ),
                    "difference_a_minus_b": eff["mean_diff"],
                    "difference_pp": eff["mean_diff"] * 100,
                    "ci95_pp": eff["ci95"] * 100,
                    "sd_diff_pp": eff["sd_diff"] * 100,
                    "mde80_pp": eff["mde80"] * 100,
                    "cohens_d": eff["cohens_d"],
                    "p_raw": eff["p"],
                    "n_pairs": eff["n"],
                }
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    for metric in metrics:
        mask = out.metric.eq(metric) & out.p_raw.notna()
        out.loc[mask, "p_bh"] = benjamini_hochberg(
            out.loc[mask, "p_raw"].to_numpy()
        )
    return out


def composition_diagnostics(dedup):
    """Family composition of retained training rows and residual
    near-neighbour links, per seed, fraction, and arm (model-independent)."""
    from src.data.load import load_hero

    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    family = load_hero(ROOT / cfg["data"]["extracted"]["hero"])["family"]
    runs = dedup[dedup.model.eq("logreg")]
    rows = []
    for (seed, fraction), g in runs.groupby(["seed", "fraction"]):
        target = g[g.arm.eq("targeted")]
        if fraction == 0 or target.empty:
            continue
        t_idx = np.asarray(json.loads(target.train_idx_json.iloc[0]))
        t_fam = pd.Series(family[t_idx]).value_counts(normalize=True)
        for arm in ("targeted", "control", "family_control"):
            for _, r in g[g.arm.eq(arm)].iterrows():
                idx = np.asarray(json.loads(r.train_idx_json))
                fam = pd.Series(family[idx]).value_counts(normalize=True)
                tv = 0.5 * fam.sub(t_fam, fill_value=0).abs().sum()
                rows.append({
                    "seed": int(seed), "fraction": float(fraction), "arm": arm,
                    "control_rep": r.control_rep, "n_train": int(len(idx)),
                    "family_tv_distance_to_targeted": float(tv),
                    "remaining_near_pairs_train_test": r.remaining_near_pairs_train_test,
                    "test_rows_with_near_neighbor_remaining":
                        r.test_rows_with_near_neighbor_remaining,
                    "jaccard_with_targeted_removal": r.jaccard_with_targeted_removal,
                })
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    summary = ROOT / "results/extension_summary"
    summary.mkdir(parents=True, exist_ok=True)
    runs, trace = scan_and_verify()
    runs.drop(columns=["train_idx_json"]).to_csv(
        summary / "extension_per_run.csv", index=False)
    trace.to_csv(summary / "trace_index.csv", index=False)

    p4 = runs[runs.study == "p4"].copy()
    p4_seed, p4_agg = aggregate_seed_means(
        p4, ["model", "threshold", "protocol"]
    )
    p4_seed.to_csv(summary / "p4_seed_means.csv", index=False)
    p4_agg.to_csv(summary / "p4_aggregated.csv", index=False)

    dedup = runs[runs.study == "deduplication"].copy()
    dedup_seed, dedup_agg = aggregate_seed_means(
        dedup, ["model", "arm", "fraction"]
    )
    dedup_seed.to_csv(summary / "dedup_seed_means.csv", index=False)
    dedup_agg.to_csv(summary / "dedup_aggregated.csv", index=False)

    # P4 against the P1 baseline (the fraction-0 targeted arm).
    baseline = dedup_seed[
        dedup_seed.arm.eq("targeted") & dedup_seed.fraction.eq(0.0)
    ]
    # One paired table per P4 threshold.
    detailed = []
    for threshold in sorted(p4_seed.threshold.unique()):
        b = p4_seed[p4_seed.threshold.eq(threshold)]
        block = paired_table(
            baseline,
            b,
            ["model"],
            ["macro_f1", "roc_auc", "balanced_accuracy"],
            "P1",
            "P4",
        )
        block["threshold"] = threshold
        detailed.append(block)
    p4_effects = pd.concat(detailed, ignore_index=True)
    for metric in p4_effects.metric.unique():
        mask = p4_effects.metric.eq(metric) & p4_effects.p_raw.notna()
        p4_effects.loc[mask, "p_bh"] = benjamini_hochberg(
            p4_effects.loc[mask, "p_raw"].to_numpy()
        )
    p4_effects.to_csv(summary / "p4_effects_vs_p1.csv", index=False)

    # Targeted removal versus the mean matched random control within each seed.
    target = dedup_seed[
        dedup_seed.arm.eq("targeted") & dedup_seed.fraction.gt(0)
    ]
    control = dedup_seed[dedup_seed.arm.eq("control")]
    effects = paired_table(
        target,
        control,
        ["model", "fraction"],
        ["macro_f1", "roc_auc", "balanced_accuracy"],
        "targeted",
        "control",
    )
    effects.to_csv(summary / "dedup_target_vs_control.csv", index=False)

    # Targeted removal versus random removal matched on family-by-class counts.
    family_control = dedup_seed[dedup_seed.arm.eq("family_control")]
    if len(family_control):
        family_effects = paired_table(
            target,
            family_control,
            ["model", "fraction"],
            ["macro_f1", "roc_auc", "balanced_accuracy"],
            "targeted",
            "family_control",
        )
        family_effects.to_csv(
            summary / "dedup_target_vs_family_control.csv", index=False
        )
    composition_diagnostics(dedup).to_csv(
        summary / "dedup_composition.csv", index=False
    )

    # Each targeted fraction against the unmodified P1 training set.
    blocks = []
    for fraction in sorted(target.fraction.unique()):
        block = paired_table(
            baseline,
            target[target.fraction.eq(fraction)],
            ["model"],
            ["macro_f1", "roc_auc", "balanced_accuracy"],
            "baseline",
            "targeted",
        )
        block["fraction"] = fraction
        blocks.append(block)
    baseline_effects = pd.concat(blocks, ignore_index=True)
    for metric in baseline_effects.metric.unique():
        mask = (
            baseline_effects.metric.eq(metric)
            & baseline_effects.p_raw.notna()
        )
        baseline_effects.loc[mask, "p_bh"] = benjamini_hochberg(
            baseline_effects.loc[mask, "p_raw"].to_numpy()
        )
    baseline_effects.to_csv(
        summary / "dedup_target_vs_baseline.csv", index=False
    )

    overview = {
        "generated_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "n_completed_runs": int(len(runs)),
        "n_verified_artifacts": int(len(trace)),
        "p4_thresholds": cfg["splits"]["p4_sensitivity_thresholds"],
        "dedup_fractions": cfg["deduplication"]["removal_fractions"],
        "matched_control_replicates": cfg["deduplication"][
            "matched_control_replicates"
        ],
        "all_artifact_hashes_verified": True,
    }
    with open(summary / "extension_overview.json", "w") as f:
        json.dump(overview, f, indent=2, sort_keys=True)
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
