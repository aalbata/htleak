"""Feature-similarity clustering and audit-manifest helpers.

P4 is defined on a frozen, model-independent representation of the complete
released feature table: columnwise median imputation followed by
standardization. An undirected edge joins rows whose cosine similarity meets
the configured threshold. Connected components, rather than independent
pairs, are the indivisible splitting units. This prevents transitive chains
of near-duplicates from crossing partitions.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def sha256_file(path: pathlib.Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def sha256_jsonable(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def frozen_audit_representation(X: np.ndarray):
    """Return globally frozen audit features and serializable fit statistics.

    The representation is used only to define data groups and diagnostic
    removals. Model preprocessing remains fit on each training partition.
    """
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xi = imp.fit_transform(np.asarray(X, dtype=np.float64))
    Xs = scaler.fit_transform(Xi)
    meta = {
        "definition": "global median imputation then global standardization",
        "purpose": "split construction and model-free leakage diagnostics only",
        "n_rows": int(Xs.shape[0]),
        "n_features": int(Xs.shape[1]),
        "imputer_medians": imp.statistics_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "representation_sha256": hashlib.sha256(
            np.ascontiguousarray(Xs, dtype="<f8").tobytes()
        ).hexdigest(),
    }
    return Xs, meta


def similarity_matrix(Xs: np.ndarray) -> np.ndarray:
    S = cosine_similarity(np.asarray(Xs, dtype=np.float64))
    np.fill_diagonal(S, 1.0)
    return S


def connected_similarity_clusters(S: np.ndarray, threshold: float) -> np.ndarray:
    """Return stable component ids for the thresholded similarity graph."""
    adjacency = np.asarray(S >= threshold, dtype=np.uint8)
    np.fill_diagonal(adjacency, 1)
    _, raw = connected_components(csr_matrix(adjacency), directed=False)
    # Stabilize ids by first row encountered, independent of scipy internals.
    remap = {}
    stable = np.empty_like(raw, dtype=np.int64)
    for i, old in enumerate(raw.tolist()):
        if old not in remap:
            remap[old] = len(remap)
        stable[i] = remap[old]
    return stable


def merge_clusters_with_design_identity(cluster_id, design_id) -> np.ndarray:
    """Union similarity components that share a released design identifier.

    This makes P4 at least as strict as P2 while retaining feature-level
    connected components as its primary grouping rule.
    """
    cluster_id = np.asarray(cluster_id, dtype=np.int64)
    design_id = np.asarray(design_id)
    n = len(cluster_id)
    parent = np.arange(n, dtype=np.int64)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for values in (cluster_id, design_id):
        first = {}
        for i, value in enumerate(values.tolist()):
            if value in first:
                union(first[value], i)
            else:
                first[value] = i

    remap = {}
    stable = np.empty(n, dtype=np.int64)
    for i in range(n):
        root = find(i)
        if root not in remap:
            remap[root] = len(remap)
        stable[i] = remap[root]
    return stable


def assert_cluster_disjoint(cluster_id, tr, va, te):
    groups = np.asarray(cluster_id)

    def selected(idx):
        return set(groups[np.asarray(idx, dtype=int)].tolist())

    gtr, gva, gte = selected(tr), selected(va), selected(te)
    assert not (gtr & gva), "train/validation similarity cluster leak"
    assert not (gtr & gte), "train/test similarity cluster leak"
    assert not (gva & gte), "validation/test similarity cluster leak"


def max_cross_similarity(S: np.ndarray, a, b) -> float:
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(np.asarray(S)[np.ix_(a, b)].max())


def assert_similarity_disjoint(S: np.ndarray, threshold: float, tr, va, te):
    tol = 1e-12
    for name, a, b in (
        ("train/validation", tr, va),
        ("train/test", tr, te),
        ("validation/test", va, te),
    ):
        observed = max_cross_similarity(S, a, b)
        assert observed < threshold - tol, (
            f"{name} similarity leak: {observed:.12f} >= {threshold:.12f}"
        )


def split_diagnostics(S, cluster_id, threshold, y, tr, va, te):
    y = np.asarray(y)
    groups = np.asarray(cluster_id)
    partitions = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        idx = np.asarray(idx, dtype=int)
        partitions[name] = {
            "n_rows": int(len(idx)),
            "n_positive": int(y[idx].sum()),
            "n_negative": int((y[idx] == 0).sum()),
            "n_clusters": int(len(np.unique(groups[idx]))),
        }
    return {
        "threshold": float(threshold),
        "partitions": partitions,
        "max_similarity_train_val": max_cross_similarity(S, tr, va),
        "max_similarity_train_test": max_cross_similarity(S, tr, te),
        "max_similarity_val_test": max_cross_similarity(S, va, te),
    }


def row_feature_hashes(X: np.ndarray) -> list[str]:
    X = np.asarray(X, dtype="<f8")
    return [
        hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
        for row in X
    ]


def build_cleaning_manifest(dataset, thresholds: Iterable[float], S: np.ndarray):
    """Create a row-level map without redistributing any feature values."""
    thresholds = [float(t) for t in thresholds]
    out = pd.DataFrame(
        {
            "sample_id": np.arange(len(dataset["y"]), dtype=int),
            "design_id": dataset["design_id"],
            "family": dataset["family"],
            "label": dataset["y"],
            "feature_row_sha256": row_feature_hashes(dataset["X"]),
        }
    )
    cluster_maps = {}
    for threshold in thresholds:
        key = threshold_key(threshold)
        groups = connected_similarity_clusters(S, threshold)
        sizes = np.bincount(groups)
        out[f"cluster_{key}"] = groups
        out[f"cluster_size_{key}"] = sizes[groups]
        cluster_maps[threshold] = groups

    primary = cluster_maps[thresholds[0]]
    keep = np.zeros(len(primary), dtype=bool)
    # Preserve one deterministic representative per (cluster, label). Mixed
    # labels are retained explicitly rather than silently resolving conflicts.
    seen = set()
    for i, pair in enumerate(zip(primary.tolist(), dataset["y"].tolist())):
        if pair not in seen:
            seen.add(pair)
            keep[i] = True
    out["retain_primary_cluster_label_representative"] = keep
    return out, cluster_maps


def threshold_key(threshold: float) -> str:
    return f"{threshold:.6f}".rstrip("0").rstrip(".").replace(".", "p")


def cluster_summary(cluster_id, y) -> dict:
    groups = np.asarray(cluster_id)
    y = np.asarray(y)
    sizes = np.bincount(groups)
    mixed = []
    for group in np.unique(groups):
        idx = np.where(groups == group)[0]
        if len(np.unique(y[idx])) > 1:
            mixed.append(int(group))
    return {
        "n_clusters": int(len(sizes)),
        "n_singletons": int((sizes == 1).sum()),
        "n_nonsingleton_clusters": int((sizes > 1).sum()),
        "largest_cluster_rows": int(sizes.max()),
        "n_mixed_label_clusters": int(len(mixed)),
        "mixed_label_cluster_ids": mixed,
        "cluster_assignment_sha256": hashlib.sha256(
            np.ascontiguousarray(groups, dtype="<i8").tobytes()
        ).hexdigest(),
    }
