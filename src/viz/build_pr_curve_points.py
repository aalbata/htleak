"""Regenerate the pooled prediction artifact used by fig_detail_pr_curves.pdf.

Only the best HERO model under each protocol is refit. Canonical committed
split manifests determine every train/validation/test row. The script checks
each regenerated run's macro-F1 against results/summary/per_run.csv before
writing curve points, so a pipeline drift cannot silently change the figure.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.load import load_hero  # noqa: E402

BEST = {"P1": "rf", "P2": "rf", "P3": "logreg"}


def preprocess(x, train, validation, test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(x[train]))
    return (
        x_train,
        scaler.transform(imputer.transform(x[validation])),
        scaler.transform(imputer.transform(x[test])),
    )


def estimator(name, parameters, fixed, seed):
    options = {**parameters, **fixed}
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **options)
    if name == "logreg":
        return LogisticRegression(random_state=seed, **options)
    raise ValueError(name)


def manifest_paths(protocol):
    if protocol in ("P1", "P2"):
        return [
            ROOT / f"data/manifests/split_hero_{protocol}_seed{seed}.json"
            for seed in range(5)
        ]
    return sorted((ROOT / "data/manifests").glob("split_hero_P3_*_seed*.json"))


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    data = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    recorded = pd.read_csv(ROOT / "results/summary/per_run.csv")
    output = []
    for protocol, model_name in BEST.items():
        y_all, p_all = [], []
        model_cfg = cfg["models"]["tabular"][model_name]
        for path in manifest_paths(protocol):
            split = json.load(open(path))
            train = np.asarray(split["train_idx"])
            validation = np.asarray(split["val_idx"])
            test = np.asarray(split["test_idx"])
            seed = int(split["seed"])
            x_train, x_validation, x_test = preprocess(
                data["X"], train, validation, test
            )
            candidates = []
            for order, parameters in enumerate(model_cfg["grid"]):
                fitted = estimator(
                    model_name, parameters, model_cfg["fixed"], seed
                ).fit(x_train, data["y"][train])
                validation_probability = fitted.predict_proba(x_validation)[:, 1]
                score = f1_score(
                    data["y"][validation],
                    validation_probability >= 0.5,
                    average="macro",
                    labels=[0, 1],
                    zero_division=0,
                )
                candidates.append((score, -order, fitted))
            fitted = max(candidates, key=lambda item: (item[0], item[1]))[2]
            probability = fitted.predict_proba(x_test)[:, 1]
            score = f1_score(
                data["y"][test],
                probability >= 0.5,
                average="macro",
                labels=[0, 1],
                zero_division=0,
            )
            fold = split.get("held_out_family")
            expected = recorded[
                (recorded.dataset == "hero")
                & (recorded.model == model_name)
                & (recorded.protocol == protocol)
                & (recorded.seed == seed)
            ]
            if protocol == "P3":
                expected = expected[expected.fold == fold]
            if len(expected) != 1 or not np.isclose(
                score, expected.macro_f1.iloc[0], atol=1e-12
            ):
                raise RuntimeError(
                    f"regeneration mismatch for {protocol}/{model_name}/"
                    f"{fold or 'none'}/seed{seed}: {score}"
                )
            y_all.append(1 - data["y"][test])
            p_all.append(1 - probability)
        precision, recall, _ = precision_recall_curve(
            np.concatenate(y_all), np.concatenate(p_all)
        )
        output.extend(
            {
                "protocol": protocol,
                "model": model_name,
                "recall": float(r),
                "precision": float(p),
            }
            for r, p in zip(recall, precision)
        )
    destination = ROOT / "results/summary/pr_curve_points.csv"
    pd.DataFrame(output).to_csv(destination, index=False)
    print(f"wrote {destination.relative_to(ROOT)} ({len(output)} points)")


if __name__ == "__main__":
    main()
