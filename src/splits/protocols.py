"""Splitting protocols P1-P4. One interface:
each returns (train_idx, val_idx, test_idx) as np.int64 arrays.

P1 random   : stratified over samples, design identity ignored (the audited practice)
P2 grouped  : StratifiedGroupKFold on design_id; no design spans partitions
P3 family   : an entire circuit family held out as test; group-aware val
P4 cluster  : similarity connected components are indivisible groups
"""
import json
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def assert_design_disjoint(design_id, tr, va, te):
    g = lambda idx: set(np.asarray(design_id)[np.asarray(idx, dtype=int)])
    leak_tt = g(tr) & g(te)
    leak_tv = g(tr) & g(va)
    leak_vt = g(va) & g(te)
    assert not leak_tt, f"train/test design leak: {sorted(leak_tt)[:5]}"
    assert not leak_tv, f"train/val design leak: {sorted(leak_tv)[:5]}"
    assert not leak_vt, f"val/test design leak: {sorted(leak_vt)[:5]}"


def p1_random(y, seed, test_frac=0.15, val_frac=0.15):
    idx = np.arange(len(y))
    trval, te = train_test_split(idx, test_size=test_frac, stratify=y,
                                 random_state=seed)
    rel_val = val_frac / (1.0 - test_frac)
    tr, va = train_test_split(trval, test_size=rel_val, stratify=y[trval],
                              random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def p2_grouped(y, design_id, seed, outer_folds=5, inner_folds=4):
    y = np.asarray(y); groups = np.asarray(design_id)
    outer = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    tr_pool, te = next(outer.split(np.zeros(len(y)), y, groups))
    inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(inner.split(np.zeros(len(tr_pool)), y[tr_pool], groups[tr_pool]))
    tr, va = tr_pool[tr_rel], tr_pool[va_rel]
    assert_design_disjoint(design_id, tr, va, te)
    return np.sort(tr), np.sort(va), np.sort(te)


def p3_family(y, design_id, family, held_out_family, seed, inner_folds=4):
    y = np.asarray(y); family = np.asarray(family)
    te = np.where(family == held_out_family)[0]
    pool = np.where(family != held_out_family)[0]
    if len(pool) == 0 or len(te) == 0:
        raise ValueError(f"family {held_out_family} yields empty partition")
    groups = np.asarray(design_id)[pool]
    inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(inner.split(np.zeros(len(pool)), y[pool], groups))
    tr, va = pool[tr_rel], pool[va_rel]
    assert_design_disjoint(design_id, tr, va, te)
    # stronger: whole family absent from train and val
    assert held_out_family not in set(np.asarray(family)[tr]), "family leaked to train"
    assert held_out_family not in set(np.asarray(family)[va]), "family leaked to val"
    return np.sort(tr), np.sort(va), np.sort(te)


def p4_clustered(y, design_id, cluster_id, seed, outer_folds=5, inner_folds=4):
    """Stratified split whose unit is a connected similarity component."""
    from src.audit.clustering import assert_cluster_disjoint

    y = np.asarray(y)
    groups = np.asarray(cluster_id)
    outer = StratifiedGroupKFold(
        n_splits=outer_folds, shuffle=True, random_state=seed
    )
    tr_pool, te = next(outer.split(np.zeros(len(y)), y, groups))
    inner = StratifiedGroupKFold(
        n_splits=inner_folds, shuffle=True, random_state=seed
    )
    tr_rel, va_rel = next(
        inner.split(np.zeros(len(tr_pool)), y[tr_pool], groups[tr_pool])
    )
    tr, va = tr_pool[tr_rel], tr_pool[va_rel]
    assert_cluster_disjoint(groups, tr, va, te)
    # P4 also inherits the stricter design-id assertion where possible.
    assert_design_disjoint(design_id, tr, va, te)
    return np.sort(tr), np.sort(va), np.sort(te)



def persist_split(path, protocol, seed, tr, va, te, design_id, extra=None):
    rec = {"protocol": protocol, "seed": int(seed),
           "train_idx": np.asarray(tr).tolist(),
           "val_idx": np.asarray(va).tolist(),
           "test_idx": np.asarray(te).tolist(),
           "train_designs": sorted(set(np.asarray(design_id)[tr])),
           "val_designs": sorted(set(np.asarray(design_id)[va])),
           "test_designs": sorted(set(np.asarray(design_id)[te]))}
    if extra:
        rec.update(extra)
    json.dump(rec, open(path, "w"))
    return rec
