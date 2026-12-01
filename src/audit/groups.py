"""Group definitions for the HERO splitting comparators.

Every comparator returns one integer group label per row; rows sharing a label
must stay in the same partition.

  exact     identical 49-feature vectors, unioned with design identifiers
  design    released design identifiers (P2)
  p4        connected components of the thresholded cosine graph on the
            frozen audit representation, unioned with design identifiers (P4)
  family    base-circuit family derived from the design identifier (P3)
"""
from __future__ import annotations

import numpy as np

from src.audit.clustering import (
    connected_similarity_clusters,
    merge_clusters_with_design_identity,
)


def exact_duplicate_groups(X, design_id):
    """Rows with bitwise-identical feature vectors (missing values treated as
    equal to each other) form one group; groups sharing a design identifier
    are then unioned."""
    X = np.asarray(X, dtype=np.float64)
    filled = np.where(np.isnan(X), -np.inf, X)
    _, inverse = np.unique(filled, axis=0, return_inverse=True)
    return merge_clusters_with_design_identity(inverse.ravel(), design_id)


def design_groups(design_id):
    _, inverse = np.unique(np.asarray(design_id), return_inverse=True)
    return inverse.ravel().astype(np.int64)


def p4_groups(S, threshold, design_id):
    return merge_clusters_with_design_identity(
        connected_similarity_clusters(S, threshold), design_id)


def family_groups(family):
    _, inverse = np.unique(np.asarray(family), return_inverse=True)
    return inverse.ravel().astype(np.int64)
