"""Hard assertions for P4 and the fixed-test removal diagnostic."""
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import (  # noqa: E402
    assert_cluster_disjoint,
    assert_similarity_disjoint,
    connected_similarity_clusters,
    frozen_audit_representation,
    merge_clusters_with_design_identity,
    similarity_matrix,
)
from src.audit.dedup import (  # noqa: E402
    matched_random_removal,
    targeted_removal,
    train_rows_near_test,
)
from src.data.load import load_hero  # noqa: E402
from src.splits.protocols import p1_random, p4_clustered  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/base.yaml"))
HERO = load_hero(ROOT / CFG["data"]["extracted"]["hero"])
XS, _ = frozen_audit_representation(HERO["X"])
SIM = similarity_matrix(XS)


def test_connected_components_close_transitive_chains():
    # 0--1 and 1--2 meet threshold, while 0--2 does not.
    S = np.array(
        [[1.0, 0.9995, 0.90], [0.9995, 1.0, 0.9995], [0.90, 0.9995, 1.0]]
    )
    groups = connected_similarity_clusters(S, 0.999)
    assert np.array_equal(groups, np.array([0, 0, 0]))


def test_cluster_assignment_is_deterministic():
    a = connected_similarity_clusters(SIM, 0.999)
    b = connected_similarity_clusters(SIM.copy(), 0.999)
    assert np.array_equal(a, b)


def test_p4_blocks_similarity_and_design_leakage():
    pure = connected_similarity_clusters(SIM, 0.999)
    groups = merge_clusters_with_design_identity(pure, HERO["design_id"])
    for seed in CFG["seeds"]:
        split = p4_clustered(HERO["y"], HERO["design_id"], groups, seed)
        assert_cluster_disjoint(groups, *split)
        assert_similarity_disjoint(SIM, 0.999, *split)


def test_full_targeted_removal_eliminates_cross_boundary_near_pairs():
    tr, va, te = p1_random(HERO["y"], 0)
    flagged, scores = train_rows_near_test(SIM, tr, te, 0.999)
    removed = targeted_removal(flagged, scores, 1.0)
    kept = np.setdiff1d(tr, removed, assume_unique=True)
    assert len(removed) == len(flagged)
    assert SIM[np.ix_(kept, te)].max() < 0.999
    assert len(va) > 0


def test_random_control_matches_target_size_and_class_counts():
    tr, _, te = p1_random(HERO["y"], 1)
    flagged, scores = train_rows_near_test(SIM, tr, te, 0.999)
    target = targeted_removal(flagged, scores, 0.5)
    control = matched_random_removal(tr, HERO["y"], target, 12345)
    assert len(target) == len(control)
    assert np.array_equal(
        np.bincount(HERO["y"][target], minlength=2),
        np.bincount(HERO["y"][control], minlength=2),
    )

