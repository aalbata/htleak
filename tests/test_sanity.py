"""Leakage, determinism, and metric checks for the pipeline."""
import pathlib
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load import load_hero, load_pt1721  # noqa: E402
from src.splits.protocols import (p1_random, p2_grouped, p3_family,  # noqa: E402
                                  assert_design_disjoint)
from src.models.tabular import preprocess, fit_predict, MLP  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402
from src.similarity.design_similarity import duplicate_report  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/base.yaml"))
HERO = load_hero(ROOT / CFG["data"]["extracted"]["hero"])
AST = load_pt1721(ROOT / CFG["data"]["extracted"]["pt1721_ast"], "pt1721_ast")


# ---- 1. label-shuffle check ----------------------------------------------
def test_label_shuffle_collapses_to_chance():
    """With shuffled labels the mean ROC-AUC and balanced accuracy over
    independent permutations must lie near chance. Single runs vary widely
    because a P2 test fold holds about four Trojan-free rows; a leak such as
    fitting on test rows shifts the mean, not only the spread."""
    tr, va, te = p2_grouped(HERO["y"], HERO["design_id"], seed=0)
    Xtr, Xva, Xte, _ = preprocess(HERO["X"], tr, va, te)
    mcfg = CFG["models"]["tabular"]["logreg"]
    aucs, baccs = [], []
    for rep in range(10):
        rng = np.random.default_rng(rep)
        prob_te, _, _ = fit_predict("logreg", mcfg["grid"], mcfg["fixed"],
                                    Xtr, rng.permutation(HERO["y"][tr]),
                                    Xva, rng.permutation(HERO["y"][va]),
                                    Xte, seed=rep)
        m = compute_metrics(HERO["y"][te], prob_te)
        baccs.append(m["balanced_accuracy"])
        if not np.isnan(m["roc_auc"]):
            aucs.append(m["roc_auc"])
        assert 0.15 <= m["balanced_accuracy"] <= 0.85  # per-run coarse bound
    assert 0.35 <= float(np.mean(baccs)) <= 0.65, \
        f"mean shuffled balanced accuracy {np.mean(baccs):.3f} not at chance -> leakage"
    assert 0.35 <= float(np.mean(aucs)) <= 0.65, \
        f"mean shuffled ROC-AUC {np.mean(aucs):.3f} not at chance -> leakage"


# ---- 2. design disjointness ------------------------------------------------
@pytest.mark.parametrize("seed", CFG["seeds"])
def test_p2_design_disjoint(seed):
    tr, va, te = p2_grouped(HERO["y"], HERO["design_id"], seed=seed)
    assert_design_disjoint(HERO["design_id"], tr, va, te)
    assert len(tr) + len(va) + len(te) == len(HERO["y"])


@pytest.mark.parametrize("fam", ["aes", "s35932", "rs232"])
def test_p3_family_disjoint(fam):
    tr, va, te = p3_family(HERO["y"], HERO["design_id"], HERO["family"], fam, seed=0)
    assert_design_disjoint(HERO["design_id"], tr, va, te)
    assert set(HERO["family"][te]) == {fam}
    assert fam not in set(HERO["family"][tr]) | set(HERO["family"][va])



# ---- 3. preprocessing fitted on train only ---------------------------------
def test_scaler_fit_on_train_only():
    tr, va, te = p1_random(HERO["y"], seed=0)
    Xtr, Xva, Xte, prep = preprocess(HERO["X"], tr, va, te)
    med = np.nanmedian(HERO["X"][tr], axis=0)
    filled = np.where(np.isnan(HERO["X"][tr]), med, HERO["X"][tr])
    assert np.allclose(prep["scaler_mean"], filled.mean(0)), \
        "scaler mean != train mean -> fitted on more than train"
    assert np.allclose(Xtr.mean(0), 0, atol=1e-9)
    assert not np.allclose(Xte.mean(0), 0, atol=1e-3), \
        "test appears centered on its own stats"


# ---- 4. determinism ---------------------------------------------------------
def test_determinism_same_seed_same_metrics():
    tr, va, te = p1_random(HERO["y"], seed=1)
    Xtr, Xva, Xte, _ = preprocess(HERO["X"], tr, va, te)
    mcfg = CFG["models"]["tabular"]["mlp"]
    small = {**mcfg["fixed"], "max_epochs": 15, "patience": 5}
    outs = []
    for _ in range(2):
        prob, _, _ = fit_predict("mlp", mcfg["grid"][:1], small,
                                 Xtr, HERO["y"][tr], Xva, HERO["y"][va], Xte, seed=3)
        outs.append(prob)
    assert np.array_equal(outs[0], outs[1]), "same seed produced different predictions"


# ---- 5. identical feature matrices across models ----------------------------
def test_identical_matrices_across_models():
    tr, va, te = p1_random(HERO["y"], seed=0)
    A = preprocess(HERO["X"], tr, va, te)
    B = preprocess(HERO["X"], tr, va, te)
    for a, b in zip(A[:3], B[:3]):
        assert np.array_equal(a, b)


# ---- 6. single-batch overfit -------------------------------------------------
def test_single_batch_overfit():
    import torch
    from src.utils.seeding import seed_everything
    seed_everything(0)
    tr, va, te = p1_random(HERO["y"], seed=0)
    Xtr, _, _, _ = preprocess(HERO["X"], tr, va, te)
    # balanced 32-row batch
    pos = np.where(HERO["y"][tr] == 1)[0][:16]
    neg = np.where(HERO["y"][tr] == 0)[0][:16]
    sel = np.concatenate([pos, neg])
    X = torch.tensor(Xtr[sel], dtype=torch.float32)
    yb = torch.tensor(HERO["y"][tr][sel], dtype=torch.float32)
    model = MLP(Xtr.shape[1], [64, 32], dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(300):
        opt.zero_grad(); loss = lossf(model(X), yb); loss.backward(); opt.step()
    acc = ((torch.sigmoid(model(X)) >= 0.5).float() == yb).float().mean().item()
    assert acc >= 0.99, f"single-batch overfit reached only {acc:.3f}; the model or loss is miswired"


# ---- 7. duplicate detection ---------------------------------------------------
def test_duplicate_report_runs_and_finds_known_dups():
    X = np.nan_to_num(HERO["X"], nan=0.0)
    tr, va, te = p1_random(HERO["y"], seed=0)
    rep = duplicate_report(X, tr=tr, te=te,
                           near=CFG["metrics"]["duplicate_cosine_near"])
    # HERO carries duplicated Circuit ids -> at least some near-dup pairs exist
    assert rep["near_duplicate_pairs"] >= 1
    assert "near_dup_pairs_spanning_train_test" in rep
