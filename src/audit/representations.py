"""Alternative release-wide audit representations for grouping sensitivity.

All are label-free transformations of the complete released feature table,
used only to define groups and diagnostics:
  zscore         median imputation, then column standardization (primary)
  raw            median imputation only
  log1p_zscore   median imputation, log(1 + x) of non-negative values, then
                 standardization
  rank_zscore    median imputation, empirical-quantile transform, then
                 standardization
euclidean_matched_similarity() expresses a Euclidean-distance graph with a
matched edge count in the form used for similarities.
"""
from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import QuantileTransformer, StandardScaler


def representation(X, name):
    imp = SimpleImputer(strategy="median").fit_transform(np.asarray(X, dtype=np.float64))
    if name == "zscore":
        return StandardScaler().fit_transform(imp)
    if name == "raw":
        return imp
    if name == "log1p_zscore":
        return StandardScaler().fit_transform(np.log1p(np.clip(imp, 0, None)))
    if name == "rank_zscore":
        q = QuantileTransformer(n_quantiles=len(imp), output_distribution="uniform")
        return StandardScaler().fit_transform(q.fit_transform(imp))
    raise ValueError(name)


def cosine_matrix(Z):
    S = cosine_similarity(np.asarray(Z, dtype=np.float64))
    np.fill_diagonal(S, 1.0)
    return S


def euclidean_matched_similarity(Z, threshold):
    """Negated Euclidean distances of Z and the negated radius at which the
    distance graph has as many edges as the cosine graph of Z at `threshold`.

    With S = -D and t = -radius, S >= t selects exactly the pairs with
    D <= radius, so the grouping and leakage-assertion code written for
    similarities applies unchanged to this distance-based graph."""
    Z = np.asarray(Z, dtype=np.float64)
    iu = np.triu_indices(len(Z), 1)
    n_edges = int((cosine_similarity(Z)[iu] >= threshold).sum())
    D = euclidean_distances(Z)
    radius = np.sort(D[iu])[max(n_edges - 1, 0)]
    return -D, -float(radius)
