"""Re-evaluation of the detector pipeline released with the HERO data.

The source repository (Kalais, 2020; Kkalais/Hardware-Trojan-Detection,
files preprocess_data.py and main.py at the pinned commit) prepares the data
as follows: drop rows with missing values; for each Trojan-free row, append
copies of the first row whose circuit name contains that row's name until the
copies match the size of that circuit group (the table grows inside the loop);
label-encode; shuffle (random_state=42); drop features with absolute Pearson
correlation above 0.95 to an earlier column; min-max scale all rows; and only
then split 70/30 at random (random_state=1). Seven classifiers are fitted with
fixed settings.

This module reproduces that pipeline ("as released") and evaluates the same
classifiers with the duplication, the correlation filter, and the scaling
fitted on training rows only, under row-level, similarity-group (P4), and
family-holdout splits. Deviations from the released code are listed in
DEVIATIONS and recorded in the output.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.utils import shuffle as sk_shuffle
from xgboost import XGBClassifier

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import frozen_audit_representation, similarity_matrix  # noqa: E402
from src.audit.groups import p4_groups  # noqa: E402
from src.data.load import CANON, family_of  # noqa: E402
from src.eval.weighted import all_metrics  # noqa: E402
from src.utils.seeding import torch_threads  # noqa: E402

PUBLISHED_ACCURACY = {  # Kalais (2020), Table 4, test-set accuracy in percent
    "mlp": 84.25, "rf": 99.0, "svm": 77.3, "gb": 99.56, "knn": 99.45,
    "lr": 71.81, "xgb": 99.45}
MODELS = ["gb", "xgb", "lr", "knn", "svm", "rf", "mlp"]
DEVIATIONS = [
    "pandas DataFrame.append replaced by pandas.concat with identical row order",
    "LabelEncoder on the label column replaced by the equivalent sorted mapping "
    "('Trojan Free' -> 0, 'Trojan Infected' -> 1)",
    "np.bool replaced by bool",
    "LogisticRegression(multi_class='ovr') omitted (removed in scikit-learn; "
    "binary liblinear is one-vs-rest)",
    "XGBClassifier uses tree_method='exact', the 2020 default for small data",
    "GradientBoostingClassifier receives random_state=seed (unset in the release)",
    "Keras MLP re-implemented in PyTorch with the same layers (15 ReLU, 75 ReLU, "
    "2 softmax), Glorot-uniform weights, zero biases, Adam(lr=1e-3, eps=1e-7), "
    "categorical cross-entropy, 50 epochs, batch size 10, no shuffling",
]


def read_release(cfg):
    return pd.read_excel(ROOT / cfg["data"]["extracted"]["hero"])


def oversample(data):
    """Released duplication loop. `data` keeps the quoted Circuit and Label
    strings of the spreadsheet."""
    free = data.loc[data["Label"] == "'Trojan Free'"].reset_index()
    for i in range(len(free)):
        name = free["Circuit"][i].replace("'", "")
        group = data[data["Circuit"].str.contains(name)]
        first = group.iloc[0:1]
        if len(group) > 1:
            data = pd.concat([data] + [first] * (len(group) - 1), ignore_index=True)
    return data


def correlation_drop(frame):
    corr = frame.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if any(upper[c] > 0.95)]


def encode(data):
    data = data.drop(columns=["Circuit"]).copy()
    data["Label"] = (data["Label"] == "'Trojan Infected'").astype(int)
    return data


class KerasLikeMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 15), nn.ReLU(), nn.Linear(15, 75),
                                 nn.ReLU(), nn.Linear(75, 2))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def fit_mlp(xtr, ytr, xte, seed):
    with torch_threads(1):
        return _fit_mlp(xtr, ytr, xte, seed)


def _fit_mlp(xtr, ytr, xte, seed):
    torch.manual_seed(seed)
    model = KerasLikeMLP(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7)
    lossf = nn.CrossEntropyLoss()
    X = torch.tensor(xtr, dtype=torch.float32)
    Y = torch.tensor(ytr, dtype=torch.long)
    for _ in range(50):
        for i in range(0, len(X), 10):
            opt.zero_grad()
            loss = lossf(model(X[i:i + 10]), Y[i:i + 10])
            loss.backward()
            opt.step()
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(xte, dtype=torch.float32)), 1)[:, 1]
    return prob.numpy().astype(np.float64)


def fit_score(name, xtr, ytr, xte, seed):
    """Return (score for class 1, hard prediction) with released settings."""
    if name == "mlp":
        p = fit_mlp(xtr, ytr, xte, seed)
        return p, (p >= 0.5).astype(int)
    if name == "gb":
        clf = GradientBoostingClassifier(learning_rate=0.1, n_estimators=75, random_state=seed)
    elif name == "xgb":
        clf = XGBClassifier(n_estimators=20, tree_method="exact", n_jobs=1)
    elif name == "lr":
        clf = LogisticRegression(random_state=0, solver="liblinear", max_iter=300)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=5, max_depth=5, random_state=1)
    elif name == "knn":
        clf = KNeighborsClassifier(n_neighbors=3)
    elif name == "svm":
        clf = SVC(kernel="rbf", C=10, gamma=1)
    else:
        raise ValueError(name)
    clf.fit(xtr, ytr)
    pred = clf.predict(xte).astype(int)
    score = clf.decision_function(xte) if name == "svm" else clf.predict_proba(xte)[:, 1]
    return np.asarray(score, dtype=np.float64), pred


def as_released(raw, split_seed):
    n_complete = int(len(raw.dropna()))
    data = oversample(raw.dropna())
    data = encode(data)
    data = sk_shuffle(data, random_state=42)
    drop = correlation_drop(data)
    assert "Label" not in drop
    data = data.drop(columns=drop)
    y = data["Label"].to_numpy()
    x = MinMaxScaler(feature_range=(0, 1)).fit_transform(data.drop(columns=["Label"]))
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=split_seed)
    keys = {r.tobytes() for r in np.ascontiguousarray(xtr)}
    twin = np.array([r.tobytes() in keys for r in np.ascontiguousarray(xte)])
    return xtr, xte, ytr, yte, twin, {"n_rows_before_duplication": n_complete,
                                      "n_rows_after_duplication": int(len(data)),
                                      "n_free_after_duplication": int((y == 0).sum()),
                                      "n_features_after_filter": int(x.shape[1]),
                                      "n_test": int(len(yte))}


def corrected_fold(raw_clean, tr, te):
    """Duplication, shuffling, correlation filter and scaling fitted on training
    rows, in the order of the released pipeline."""
    train = oversample(raw_clean.iloc[tr].reset_index(drop=True))
    train = encode(train)
    train = sk_shuffle(train, random_state=42)
    test = encode(raw_clean.iloc[te].reset_index(drop=True))
    drop = correlation_drop(train)
    assert "Label" not in drop
    feats = [c for c in train.columns if c not in drop and c != "Label"]
    scaler = MinMaxScaler(feature_range=(0, 1)).fit(train[feats])
    return (scaler.transform(train[feats]), train["Label"].to_numpy(),
            scaler.transform(test[feats]), test["Label"].to_numpy())


def summarise(y, score, pred, extra):
    m = all_metrics(y, score, pred)
    m.update(extra)
    return m


def mlp_seed_spread(raw, seeds):
    """Test results of the re-implemented MLP on the released split for several
    initialization seeds. The released code sets no seed for this model, so its
    reported accuracy is one unseeded run."""
    xtr, xte, ytr, yte, twin, _ = as_released(raw, 1)
    rows = []
    for seed in seeds:
        score, pred = fit_score("mlp", xtr, ytr, xte, seed=int(seed))
        m = all_metrics(yte, score, pred)
        rows.append({"seed": int(seed), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "recall_free": m["recall_free"],
                     "accuracy_without_identical_training_row":
                         float((pred[~twin] == yte[~twin]).mean())})
    return pd.DataFrame(rows)


def main(only=None):
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    out = ROOT / "results/published"
    out.mkdir(parents=True, exist_ok=True)
    raw = read_release(cfg)
    with open(out / "deviations.json", "w") as f:
        json.dump({"source_files": ["preprocess_data.py", "main.py"],
                   "source_commit": "1384bb113bf4a468ab51ef06e94b47636e33d19e",
                   "deviations": DEVIATIONS,
                   "environment": "All classifiers run in the library versions pinned in "
                                  "requirements.txt; the software environment of 2020 was "
                                  "not rebuilt."}, f, indent=2)
    spread = mlp_seed_spread(raw, cfg["published"]["mlp_initialization_seeds"])
    spread.to_csv(out / "mlp_seed_spread.csv", index=False)
    print(spread.accuracy.describe().round(4).to_string())
    if only == "mlp_seeds":
        return

    # 1. As released: published split (random_state=1) and four further seeds.
    rows = []
    for split_seed in [1, 0, 2, 3, 4]:
        xtr, xte, ytr, yte, twin, meta = as_released(raw, split_seed)
        for name in MODELS:
            score, pred = fit_score(name, xtr, ytr, xte, seed=split_seed)
            base = {"design": "as_released", "split_seed": split_seed, "model": name,
                    "published_accuracy_pct": PUBLISHED_ACCURACY[name], **meta,
                    "test_rows_with_identical_training_row": int(twin.sum())}
            rows.append({**base, "subset": "all", **summarise(yte, score, pred, {})})
            for label, mask in (("with_identical_training_row", twin),
                                ("without_identical_training_row", ~twin)):
                if mask.sum():
                    rows.append({**base, "subset": label, "subset_rows": int(mask.sum()),
                                 "subset_free_rows": int((yte[mask] == 0).sum()),
                                 **summarise(yte[mask], score[mask], pred[mask], {})})

    # 2. Corrected order under three split designs with pooled out-of-fold
    #    predictions over the 906 complete rows (P3: the held-out families).
    clean = raw.dropna().reset_index(drop=True)
    y = (clean["Label"] == "'Trojan Infected'").astype(int).to_numpy()
    design = np.array([CANON(c) for c in clean["Circuit"]])
    family = np.array([family_of(d) for d in design])
    from src.data.load import load_hero
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    complete = ~np.isnan(hero["X"]).any(axis=1)
    Xs, _ = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    groups = p4_groups(S, float(cfg["splits"]["p4_primary_threshold"]),
                       hero["design_id"])[complete]
    counts = pd.Series(family).value_counts()
    held = sorted(counts[counts >= cfg["splits"]["p3_min_family_rows_hero"]].index)
    pooled = []
    for rep in cfg["cv"]["repetitions"]:
        designs = {
            "corrected_P1": list(StratifiedKFold(5, shuffle=True, random_state=rep)
                                 .split(np.zeros(len(y)), y)),
            "corrected_P4": list(StratifiedGroupKFold(5, shuffle=True, random_state=rep)
                                 .split(np.zeros(len(y)), y, groups)),
            "corrected_P3": [(np.where(family != f)[0], np.where(family == f)[0]) for f in held],
        }
        for dname, folds in designs.items():
            for name in MODELS:
                for k, (tr, te) in enumerate(folds):
                    xtr, ytr, xte, yte = corrected_fold(clean, tr, te)
                    score, pred = fit_score(name, xtr, ytr, xte, seed=rep)
                    pooled.append(pd.DataFrame({"design": dname, "rep": rep, "model": name,
                                                "fold": k, "sample_id": te, "y_true": yte,
                                                "score": score, "pred": pred}))
    pooled = pd.concat(pooled, ignore_index=True)
    pooled.to_parquet(out / "corrected_predictions.parquet", index=False)
    for (dname, name, rep), g in pooled.groupby(["design", "model", "rep"]):
        g = g.sort_values("sample_id")
        assert g.sample_id.is_unique
        rows.append({"design": dname, "split_seed": rep, "model": name,
                     "published_accuracy_pct": PUBLISHED_ACCURACY[name], "subset": "all",
                     "n_test": int(len(g)),
                     **summarise(g.y_true.to_numpy(), g.score.to_numpy(), g.pred.to_numpy(), {})})
    res = pd.DataFrame(rows)
    res.to_csv(out / "kalais_case_study.csv", index=False)
    show = res[res.subset == "all"].groupby(["design", "model"])[
        ["accuracy", "macro_f1", "balanced_accuracy", "recall_free", "roc_auc"]].mean()
    print(show.round(3).to_string())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["mlp_seeds"], default=None)
    main(**vars(parser.parse_args()))
