"""Tabular models: logreg, rf, xgb, mlp. All models receive the same matrices
(median imputation and standardization fitted on training rows only).
Hyperparameters are selected on validation rows only, with the same search
budget (four configurations) for every model."""
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.utils.seeding import seed_everything, torch_threads


def preprocess(X, tr, va, te):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X[tr]))
    Xva = sc.transform(imp.transform(X[va]))
    Xte = sc.transform(imp.transform(X[te]))
    return Xtr, Xva, Xte, {"imputer_medians": imp.statistics_.tolist(),
                           "scaler_mean": sc.mean_.tolist(),
                           "scaler_scale": sc.scale_.tolist()}


class MLP(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        h1, h2 = hidden
        self.body = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(h1, h2), nn.ReLU())
        self.head = nn.Linear(h2, 1)

    def forward(self, x, return_emb=False):
        z = self.body(x)
        out = self.head(z).squeeze(-1)
        return (out, z) if return_emb else out


def _fit_mlp(Xtr, ytr, Xva, yva, cfg, fixed, seed):
    seed_everything(seed)
    model = MLP(Xtr.shape[1], fixed["hidden"], cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    pos_w = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)], dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32); yva_t = torch.tensor(yva, dtype=torch.float32)
    best, best_state, wait, curve = -np.inf, None, 0, []
    bs = fixed["batch_size"]
    for epoch in range(fixed["max_epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[b]), ytr_t[b])
            loss.backward(); opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vloss = float(lossf(model(Xva_t), yva_t))
            vprob = torch.sigmoid(model(Xva_t)).numpy()
        vf1 = _macro_f1(yva, (vprob >= 0.5).astype(int))
        curve.append((epoch, tot / len(Xtr_t), vloss, vf1))
        if vf1 > best:
            best, best_state, wait = vf1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= fixed["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best, curve


def _macro_f1(y, yhat):
    from sklearn.metrics import f1_score
    return f1_score(y, yhat, average="macro", labels=[0, 1], zero_division=0)


def fit_predict(name, grid, fixed, Xtr, ytr, Xva, yva, Xte, seed):
    """Fit every configuration of the grid, keep the one with the highest
    validation macro-F1, and return (test probabilities, validation
    probabilities, a dictionary with the chosen configuration and timings)."""
    t0 = time.time()
    results = []
    for cfg in grid:
        if name == "logreg":
            m = LogisticRegression(random_state=seed, **cfg, **fixed).fit(Xtr, ytr)
            vp = m.predict_proba(Xva)[:, 1]
            results.append((_macro_f1(yva, (vp >= 0.5).astype(int)), cfg, m))
        elif name == "rf":
            kw = {k: v for k, v in {**cfg, **fixed}.items()}
            m = RandomForestClassifier(random_state=seed, **kw).fit(Xtr, ytr)
            vp = m.predict_proba(Xva)[:, 1]
            results.append((_macro_f1(yva, (vp >= 0.5).astype(int)), cfg, m))
        elif name == "xgb":
            spw = float((len(ytr) - ytr.sum()) / max(ytr.sum(), 1))
            m = XGBClassifier(random_state=seed, scale_pos_weight=spw,
                              **cfg, **fixed)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            vp = m.predict_proba(Xva)[:, 1]
            results.append((_macro_f1(yva, (vp >= 0.5).astype(int)), cfg, m))
        elif name == "mlp":
            with torch_threads(fixed.get("torch_threads")):
                m, vf1, curve = _fit_mlp(Xtr, ytr, Xva, yva, cfg, fixed, seed)
            results.append((vf1, cfg, (m, curve)))
        else:
            raise ValueError(name)
    results.sort(key=lambda r: r[0], reverse=True)
    best_v, best_cfg, best_m = results[0]
    extras = {"chosen_config": best_cfg, "val_macro_f1": float(best_v),
              "train_seconds": time.time() - t0}
    if name == "mlp":
        model, curve = best_m
        model.eval()
        with torch.no_grad(), torch_threads(fixed.get("torch_threads")):
            t1 = time.time()
            logits, emb = model(torch.tensor(Xte, dtype=torch.float32), return_emb=True)
            prob_te = torch.sigmoid(logits).numpy()
            extras["infer_seconds"] = time.time() - t1
            prob_va = torch.sigmoid(model(torch.tensor(Xva, dtype=torch.float32))).numpy()
        extras["embeddings_te"] = emb.numpy()
        extras["curve"] = curve
    else:
        t1 = time.time()
        prob_te = best_m.predict_proba(Xte)[:, 1]
        extras["infer_seconds"] = time.time() - t1
        prob_va = best_m.predict_proba(Xva)[:, 1]
        if name in ("rf", "xgb"):
            extras["importances"] = best_m.feature_importances_.tolist()
    return prob_te, prob_va, extras
