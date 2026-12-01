"""Run the single-split P4 comparators and the fixed-test removal diagnostic on HERO.

Every run writes a self-contained artifact directory; the summary in
results/extension_summary is rebuilt from those directories by
``src/audit/aggregate_extension.py``.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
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

from src.audit.clustering import (  # noqa: E402
    assert_cluster_disjoint,
    assert_similarity_disjoint,
    build_cleaning_manifest,
    cluster_summary,
    frozen_audit_representation,
    merge_clusters_with_design_identity,
    sha256_file,
    sha256_jsonable,
    similarity_matrix,
    split_diagnostics,
    threshold_key,
)
from src.audit.dedup import (  # noqa: E402
    family_matched_random_removal,
    matched_random_removal,
    removal_diagnostics,
    targeted_removal,
    train_rows_near_test,
)
from src.data.load import load_hero  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402
from src.models.tabular import fit_predict, preprocess  # noqa: E402
from src.splits.protocols import p1_random, p4_clustered  # noqa: E402

MODELS = ["logreg", "rf", "xgb", "mlp"]


def environment_record():
    import joblib
    import matplotlib
    import os
    import openpyxl
    import pyarrow
    import pytest
    import scipy
    import sklearn
    import torch
    import torch_geometric
    import xgboost
    import yaml

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "source-archive-no-git-metadata"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": int(os.cpu_count() or 1),
        "cpu_only": True,
        "thread_limits": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
            if os.environ.get(name) is not None
        },
        "git_commit": commit,
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "xgboost": xgboost.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
            "openpyxl": openpyxl.__version__,
            "pyarrow": pyarrow.__version__,
            "pytest": pytest.__version__,
            "pyyaml": yaml.__version__,
            "torch_geometric": torch_geometric.__version__,
        },
    }


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)


def artifact_hashes(run_dir):
    names = [
        "experiment.json",
        "environment.json",
        "split.json",
        "metrics.json",
        "timing.json",
        "predictions.parquet",
        "val_predictions.parquet",
        "training_curve.csv",
    ]
    return {
        name: sha256_file(run_dir / name)
        for name in names
        if (run_dir / name).exists()
    }


def run_one(hero, model, split, cfg, env, experiment, run_id, resume=True):
    run_dir = ROOT / "results/extension_runs" / run_id
    if resume and (run_dir / "trace.json").exists():
        return
    tr, va, te = (np.asarray(x, dtype=int) for x in split)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"empty split for {run_id}")
    if len(np.unique(hero["y"][tr])) < 2 or len(np.unique(hero["y"][va])) < 2:
        raise ValueError(f"training/validation lost a class for {run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)

    Xtr, Xva, Xte, prep = preprocess(hero["X"], tr, va, te)
    mcfg = cfg["models"]["tabular"][model]
    started = time.time()
    prob_te, prob_va, extras = fit_predict(
        model,
        mcfg["grid"],
        mcfg["fixed"],
        Xtr,
        hero["y"][tr],
        Xva,
        hero["y"][va],
        Xte,
        int(experiment["seed"]),
    )
    wall = time.time() - started
    metrics = compute_metrics(
        hero["y"][te], prob_te, cfg["metrics"]["threshold"]
    )
    pred = pd.DataFrame(
        {
            "sample_id": te,
            "design_id": hero["design_id"][te],
            "family": hero["family"][te],
            "y_true": hero["y"][te],
            "y_prob": prob_te,
            "y_pred": (
                prob_te >= cfg["metrics"]["threshold"]
            ).astype(int),
        }
    )

    experiment = {
        **experiment,
        "run_id": run_id,
        "model": model,
        "config_snapshot_sha256": sha256_jsonable(cfg),
        "model_grid": mcfg["grid"],
        "model_fixed": mcfg["fixed"],
        "dataset": "hero",
    }
    split_record = {
        "train_idx": tr.tolist(),
        "val_idx": va.tolist(),
        "test_idx": te.tolist(),
        "train_idx_sha256": sha256_jsonable(tr.tolist()),
        "val_idx_sha256": sha256_jsonable(va.tolist()),
        "test_idx_sha256": sha256_jsonable(te.tolist()),
        "preprocessing_fit_on": "train_idx only",
        "preprocessing": prep,
        **experiment.pop("split_diagnostics", {}),
    }
    json_write(run_dir / "experiment.json", experiment)
    json_write(run_dir / "environment.json", env)
    json_write(run_dir / "split.json", split_record)
    json_write(run_dir / "metrics.json", metrics)
    json_write(
        run_dir / "timing.json",
        {
            "wall_seconds": wall,
            "training_seconds": extras.get("train_seconds"),
            "inference_seconds": extras.get("infer_seconds"),
            "chosen_config": extras.get("chosen_config"),
            "validation_macro_f1": extras.get("val_macro_f1"),
        },
    )
    pred.to_parquet(run_dir / "predictions.parquet", index=False)
    pd.DataFrame(
        {
            "sample_id": va,
            "y_true": hero["y"][va],
            "y_prob": np.asarray(prob_va, dtype=np.float64),
        }
    ).to_parquet(run_dir / "val_predictions.parquet", index=False)
    if "curve" in extras:
        pd.DataFrame(
            extras["curve"],
            columns=["epoch", "train_loss", "val_loss", "val_macro_f1"],
        ).to_csv(run_dir / "training_curve.csv", index=False)
    json_write(
        run_dir / "trace.json",
        {
            "source_checksums": experiment["source_checksums"],
            "artifact_sha256": artifact_hashes(run_dir),
        },
    )


def source_checksums(cfg):
    raw = ROOT / cfg["data"]["raw_dir"]
    paths = [
        raw / "Kkalais_Hardware-Trojan-Detection.tar.gz",
        raw / "PT1721_Hardware-Trojan-Detection.tar.gz",
        ROOT / cfg["data"]["extracted"]["hero"],
        ROOT / cfg["data"]["extracted"]["pt1721_ast"],
        ROOT / cfg["data"]["extracted"]["pt1721_dfg"],
        ROOT / "configs/base.yaml",
    ]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}


def prepare_manifests(hero, cfg, S, representation_meta, checksums):
    man = ROOT / "data/manifests"
    man.mkdir(parents=True, exist_ok=True)
    thresholds = cfg["splits"]["p4_sensitivity_thresholds"]
    clean, pure_maps = build_cleaning_manifest(hero, thresholds, S)
    p4_maps = {}
    definitions = {}
    for threshold in thresholds:
        key = threshold_key(threshold)
        pure = pure_maps[float(threshold)]
        merged = merge_clusters_with_design_identity(pure, hero["design_id"])
        clean[f"p4_group_{key}"] = merged
        p4_maps[float(threshold)] = merged
        definitions[key] = {
            "threshold": float(threshold),
            "similarity_components": cluster_summary(pure, hero["y"]),
            "p4_groups_after_design_union": cluster_summary(merged, hero["y"]),
        }
    clean.to_csv(man / "hero_cleaning_manifest.csv", index=False)
    json_write(man / "audit_representation.json", representation_meta)
    json_write(man / "cluster_definitions.json", definitions)
    json_write(man / "source_checksums.json", checksums)
    return p4_maps


def run_p4(hero, cfg, S, p4_maps, env, checksums, resume):
    man = ROOT / "data/manifests"
    for threshold in cfg["splits"]["p4_sensitivity_thresholds"]:
        threshold = float(threshold)
        key = threshold_key(threshold)
        groups = p4_maps[threshold]
        for seed in cfg["seeds"]:
            split = p4_clustered(
                hero["y"],
                hero["design_id"],
                groups,
                seed,
                cfg["splits"]["p4_outer_folds"],
                cfg["splits"]["p4_inner_folds"],
            )
            assert_cluster_disjoint(groups, *split)
            assert_similarity_disjoint(S, threshold, *split)
            diag = split_diagnostics(
                S, groups, threshold, hero["y"], *split
            )
            split_manifest = {
                "protocol": "P4",
                "seed": int(seed),
                "threshold": threshold,
                "cluster_assignment_sha256": cluster_summary(
                    groups, hero["y"]
                )["cluster_assignment_sha256"],
                "train_idx": split[0].tolist(),
                "val_idx": split[1].tolist(),
                "test_idx": split[2].tolist(),
                **diag,
            }
            json_write(
                man / f"split_hero_P4_thr{key}_seed{seed}.json",
                split_manifest,
            )
            for model in MODELS:
                run_id = f"p4-hero-{model}-thr{key}-seed{seed}"
                run_one(
                    hero,
                    model,
                    split,
                    cfg,
                    env,
                    {
                        "study": "p4",
                        "protocol": "P4",
                        "seed": int(seed),
                        "threshold": threshold,
                        "source_checksums": checksums,
                        "split_diagnostics": diag,
                    },
                    run_id,
                    resume,
                )


def run_dedup(hero, cfg, S, env, checksums, resume):
    threshold = float(cfg["deduplication"]["similarity_threshold"])
    fractions = [float(x) for x in cfg["deduplication"]["removal_fractions"]]
    n_controls = int(cfg["deduplication"]["matched_control_replicates"])
    man = ROOT / "data/manifests"

    for seed in cfg["deduplication"]["seeds"]:
        tr0, va, te = p1_random(
            hero["y"],
            seed,
            cfg["splits"]["test_frac"],
            cfg["splits"]["val_frac"],
        )
        flagged, scores = train_rows_near_test(S, tr0, te, threshold)
        order = np.argsort(flagged)
        flag_manifest = pd.DataFrame(
            {
                "sample_id": flagged[order],
                "max_similarity_to_p1_test": scores[order],
                "label": hero["y"][flagged[order]],
            }
        )
        flag_manifest.to_csv(
            man / f"dedup_candidates_seed{seed}.csv", index=False
        )

        for fraction in fractions:
            target_removed = targeted_removal(flagged, scores, fraction)
            target_tr = np.setdiff1d(tr0, target_removed, assume_unique=True)
            diag = removal_diagnostics(
                S, threshold, hero["y"], tr0, target_tr, te, target_removed
            )
            if fraction >= 1:
                assert diag["remaining_near_pairs_train_test"] == 0
            fraction_key = f"{fraction:.2f}".replace(".", "p")
            split = (target_tr, va, te)
            json_write(
                man / f"split_hero_dedup_target_f{fraction_key}_seed{seed}.json",
                {
                    "study": "deduplication",
                    "arm": "targeted",
                    "fraction": fraction,
                    "seed": int(seed),
                    "threshold": threshold,
                    "train_idx": target_tr.tolist(),
                    "val_idx": va.tolist(),
                    "test_idx": te.tolist(),
                    "removed_idx": target_removed.tolist(),
                    **diag,
                },
            )
            for model in MODELS:
                run_one(
                    hero,
                    model,
                    split,
                    cfg,
                    env,
                    {
                        "study": "deduplication",
                        "protocol": "P1-dedup-diagnostic",
                        "arm": "targeted",
                        "fraction": fraction,
                        "control_rep": None,
                        "seed": int(seed),
                        "threshold": threshold,
                        "source_checksums": checksums,
                        "split_diagnostics": diag,
                    },
                    f"dedup-hero-{model}-target-f{fraction_key}-seed{seed}",
                    resume,
                )

            if fraction == 0:
                continue
            for rep in range(n_controls):
                control_seed = 100_000 + seed * 1_000 + int(round(fraction * 100)) * 10 + rep
                control_removed = matched_random_removal(
                    tr0, hero["y"], target_removed, control_seed
                )
                control_tr = np.setdiff1d(
                    tr0, control_removed, assume_unique=True
                )
                # Exact matching by size and class is a hard assertion.
                assert len(control_removed) == len(target_removed)
                assert np.array_equal(
                    np.bincount(hero["y"][control_removed], minlength=2),
                    np.bincount(hero["y"][target_removed], minlength=2),
                )
                control_diag = removal_diagnostics(
                    S,
                    threshold,
                    hero["y"],
                    tr0,
                    control_tr,
                    te,
                    control_removed,
                )
                for model in MODELS:
                    run_one(
                        hero,
                        model,
                        (control_tr, va, te),
                        cfg,
                        env,
                        {
                            "study": "deduplication",
                            "protocol": "P1-matched-random-removal",
                            "arm": "control",
                            "fraction": fraction,
                            "control_rep": int(rep),
                            "seed": int(seed),
                            "random_removal_seed": int(control_seed),
                            "threshold": threshold,
                            "source_checksums": checksums,
                            "split_diagnostics": control_diag,
                        },
                        (
                            f"dedup-hero-{model}-control-f{fraction_key}"
                            f"-rep{rep}-seed{seed}"
                        ),
                        resume,
                    )


def run_dedup_family_controls(hero, cfg, S, env, checksums, resume):
    """Random removals matched to the targeted removal on size, class, and
    family-by-class counts."""
    threshold = float(cfg["deduplication"]["similarity_threshold"])
    fractions = [float(x) for x in cfg["deduplication"]["removal_fractions"]]
    n_controls = int(cfg["deduplication"]["matched_control_replicates"])
    family = hero["family"]
    for seed in cfg["deduplication"]["seeds"]:
        tr0, va, te = p1_random(
            hero["y"], seed, cfg["splits"]["test_frac"], cfg["splits"]["val_frac"])
        flagged, scores = train_rows_near_test(S, tr0, te, threshold)
        for fraction in fractions:
            if fraction == 0:
                continue
            target_removed = targeted_removal(flagged, scores, fraction)
            fraction_key = f"{fraction:.2f}".replace(".", "p")
            for rep in range(n_controls):
                control_seed = (200_000 + seed * 1_000
                                + int(round(fraction * 100)) * 10 + rep)
                removed = family_matched_random_removal(
                    tr0, hero["y"], family, target_removed, control_seed)
                kept = np.setdiff1d(tr0, removed, assume_unique=True)
                assert len(removed) == len(target_removed)
                cell = lambda idx: sorted(zip(family[idx].tolist(), hero["y"][idx].tolist()))
                assert cell(removed) == cell(target_removed)
                diag = removal_diagnostics(
                    S, threshold, hero["y"], tr0, kept, te, removed)
                inter = len(np.intersect1d(removed, target_removed))
                diag["jaccard_with_targeted_removal"] = float(
                    inter / len(np.union1d(removed, target_removed)))
                for model in MODELS:
                    run_one(
                        hero, model, (kept, va, te), cfg, env,
                        {
                            "study": "deduplication",
                            "protocol": "P1-family-matched-random-removal",
                            "arm": "family_control",
                            "fraction": fraction,
                            "control_rep": int(rep),
                            "seed": int(seed),
                            "random_removal_seed": int(control_seed),
                            "threshold": threshold,
                            "source_checksums": checksums,
                            "split_diagnostics": diag,
                        },
                        (f"dedup-hero-{model}-famcontrol-f{fraction_key}"
                         f"-rep{rep}-seed{seed}"),
                        resume,
                    )


def main(stage="all", no_resume=False):
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    Xs, representation_meta = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    checksums = source_checksums(cfg)
    p4_maps = prepare_manifests(
        hero, cfg, S, representation_meta, checksums
    )
    env = environment_record()
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if stage in ("all", "p4"):
        run_p4(hero, cfg, S, p4_maps, env, checksums, not no_resume)
    if stage in ("all", "dedup"):
        run_dedup(hero, cfg, S, env, checksums, not no_resume)
    if stage in ("all", "dedup_family"):
        run_dedup_family_controls(hero, cfg, S, env, checksums, not no_resume)
    print(
        json.dumps(
            {
                "started_utc": started,
                "finished_utc": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "stage": stage,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "p4", "dedup", "dedup_family"],
                        default="all")
    parser.add_argument("--no-resume", action="store_true")
    main(**vars(parser.parse_args()))
