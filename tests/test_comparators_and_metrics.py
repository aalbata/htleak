"""Checks for the comparators, the common-population folds, the weighted
metrics used by the group bootstrap, the removal controls, and the replicated
released pipeline."""
import pathlib
import sys

import numpy as np
import pytest
import yaml
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import frozen_audit_representation, similarity_matrix  # noqa: E402
from src.audit.dedup import (family_matched_random_removal,  # noqa: E402
                             targeted_removal, train_rows_near_test)
from src.audit.groups import exact_duplicate_groups  # noqa: E402
from src.data.load import load_hero  # noqa: E402
from src.eval.weighted import all_metrics, all_metrics_batch  # noqa: E402
from src.run_cv import comparator_groups, held_out_families, outer_folds  # noqa: E402
from src.splits.protocols import p1_random  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/base.yaml"))
HERO = load_hero(ROOT / CFG["data"]["extracted"]["hero"])
XS, _ = frozen_audit_representation(HERO["X"])
SIM = similarity_matrix(XS)


def test_weighted_metrics_equal_expanded_sample():
    rng = np.random.default_rng(0)
    y = (rng.random(300) > 0.1).astype(int)
    p = np.round(rng.random(300), 2)
    w = rng.integers(0, 4, 300)
    yy, pp = np.repeat(y, w), np.repeat(p, w)
    m = all_metrics(y, p, (p >= 0.5).astype(int), w.astype(float))
    assert np.isclose(m["macro_f1"], f1_score(yy, pp >= 0.5, average="macro"))
    assert np.isclose(m["balanced_accuracy"], balanced_accuracy_score(yy, pp >= 0.5))
    assert np.isclose(m["roc_auc"], roc_auc_score(yy, pp))
    assert np.isclose(m["pr_auc_free"], average_precision_score(1 - yy, 1 - pp))


def test_batch_metrics_equal_scalar_metrics():
    rng = np.random.default_rng(1)
    y = (rng.random(200) > 0.05).astype(int)
    p = rng.random(200)
    W = rng.integers(0, 3, (20, 200)).astype(float)
    batch = all_metrics_batch(y, p, (p >= 0.5).astype(int), W)
    for i in range(20):
        single = all_metrics(y, p, (p >= 0.5).astype(int), W[i])
        for k, v in single.items():
            assert np.isclose(v, batch[k][i], equal_nan=True), k


def test_exact_duplicate_groups_join_identical_rows():
    groups = exact_duplicate_groups(HERO["X"], HERO["design_id"])
    filled = np.where(np.isnan(HERO["X"]), -np.inf, HERO["X"])
    _, inverse = np.unique(filled, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for g in np.unique(inverse):
        idx = np.where(inverse == g)[0]
        assert len(set(groups[idx])) == 1


@pytest.mark.parametrize("protocol", ["P1", "PX", "P2", "P4_0p999", "P3"])
def test_comparator_folds_partition_rows_once(protocol):
    thresholds = [float(t) for t in CFG["splits"]["p4_sensitivity_thresholds"]]
    groups, checks = comparator_groups(HERO, SIM, thresholds)
    groups["P3"] = None
    families = held_out_families(HERO["family"], CFG["splits"]["p3_min_family_rows_hero"])
    folds = outer_folds(protocol, HERO["y"], groups[protocol], HERO["family"], families, 0, 5)
    tested = np.concatenate([te for _, te, _ in folds])
    assert len(tested) == len(np.unique(tested))
    expected = 907 if protocol != "P3" else int(np.isin(HERO["family"], families).sum())
    assert len(tested) == expected
    for pool, te, _ in folds:
        assert not set(pool) & set(te)
        if groups[protocol] is not None:
            assert not set(groups[protocol][pool]) & set(groups[protocol][te])
        if protocol in checks:
            S, t = checks[protocol]
            assert S[np.ix_(pool, te)].max() < t


def test_family_matched_control_matches_family_and_class_counts():
    tr, _, te = p1_random(HERO["y"], 2)
    flagged, scores = train_rows_near_test(SIM, tr, te, 0.999)
    target = targeted_removal(flagged, scores, 0.5)
    control = family_matched_random_removal(tr, HERO["y"], HERO["family"], target, 7)
    cells = lambda idx: sorted(zip(HERO["family"][idx].tolist(), HERO["y"][idx].tolist()))
    assert cells(control) == cells(target)
    assert set(control) <= set(tr)


def test_released_pipeline_duplication_counts():
    from src.published.kalais_case_study import as_released, read_release
    xtr, xte, ytr, yte, twin, meta = as_released(read_release(CFG), 1)
    assert meta["n_rows_before_duplication"] == 906
    assert meta["n_rows_after_duplication"] == len(xtr) + len(xte) == 3026
    assert meta["n_free_after_duplication"] == 2141
    assert meta["n_features_after_filter"] == xtr.shape[1] == 25
    assert len(yte) == 908 and int((yte == 0).sum()) == 648
    assert int(twin.sum()) == 656
    assert ((yte == 0) <= twin).all(), "a Trojan-free test row lacks an identical training row"


def test_duplication_loop_copies_one_row_per_circuit_group():
    from src.analysis.released_pipeline_analysis import duplication_facts
    from src.published.kalais_case_study import read_release
    facts = duplication_facts(read_release(CFG))
    assert facts["appended_copies"] == facts["copies_of_trojan_free_rows"] == 2120
    assert facts["trojan_free_rows"] == 21 and facts["distinct_rows_copied"] == 15
    assert facts["test_rows_identical_in_retained_features"] == 656
    assert facts["test_rows_identical_in_all_features"] == 655
    assert (facts["trojan_free_test_rows_identical_in_all_features"]
            == facts["trojan_free_test_rows"] == 648)


@pytest.mark.parametrize("name", [s["name"] for s in CFG["cv"]["sensitivity_comparators"]])
def test_sensitivity_comparator_folds_keep_their_graph_disjoint(name):
    thresholds = [float(t) for t in CFG["splits"]["p4_sensitivity_thresholds"]]
    groups, checks = comparator_groups(HERO, SIM, thresholds,
                                       CFG["cv"]["sensitivity_comparators"])
    families = held_out_families(HERO["family"], CFG["splits"]["p3_min_family_rows_hero"])
    folds = outer_folds(name, HERO["y"], groups[name], HERO["family"], families, 0, 5)
    tested = np.concatenate([te for _, te, _ in folds])
    assert sorted(tested.tolist()) == list(range(len(HERO["y"])))
    S, t = checks[name]
    for pool, te, _ in folds:
        assert not set(groups[name][pool]) & set(groups[name][te])
        assert S[np.ix_(pool, te)].max() < t


def test_euclidean_graph_has_the_cosine_edge_count():
    from src.audit.representations import euclidean_matched_similarity
    S, t = euclidean_matched_similarity(XS, 0.999)
    iu = np.triu_indices(len(XS), 1)
    cosine_edges = int((SIM[iu] >= 0.999).sum())
    euclidean_edges = int((S[iu] >= t).sum())
    # Equal up to distances tied with the radius.
    assert cosine_edges <= euclidean_edges <= cosine_edges + 5


def test_group_structure_counts_every_pair_once():
    from src.audit.census import group_structure
    summary, by_group = group_structure(HERO, SIM, [0.999])
    row = summary.iloc[0]
    assert row.within_pairs == sum(n * (n - 1) // 2 for n in by_group.rows)
    assert row.direct_pairs + row.chained_pairs + row.identifier_only_pairs == row.within_pairs
    # Every pair at or above the threshold lies inside one group.
    iu = np.triu_indices(len(HERO["y"]), 1)
    assert row.direct_pairs == int((SIM[iu] >= 0.999).sum())
    assert by_group.rows.sum() == len(HERO["y"])
    assert row.min_chained_similarity < 0.999
    assert row.min_within_similarity == min(row.min_chained_similarity,
                                            row.min_identifier_only_similarity)


def test_group_structure_separates_chains_from_identifier_joins():
    from src.audit.census import free_row_groups, group_structure
    # Rows 0-1-2 form a chain (0~1 and 1~2 are near duplicates, 0~2 is not);
    # row 3 is dissimilar but shares the design identifier of row 2; row 4 is alone.
    S = np.array([[1.0, 0.9995, 0.90, 0.10, 0.0],
                  [0.9995, 1.0, 0.9995, 0.20, 0.0],
                  [0.90, 0.9995, 1.0, 0.30, 0.0],
                  [0.10, 0.20, 0.30, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0, 1.0]])
    toy = {"y": np.array([1, 1, 1, 0, 0]),
           "family": np.array(["a", "a", "a", "a", "b"]),
           "design_id": np.array(["a_t1", "a_t2", "a", "a", "b"])}
    summary, by_group = group_structure(toy, S, [0.999])
    row = summary.iloc[0]
    assert row.n_groups == 2 and row.largest_group_rows == 4
    assert (row.within_pairs, row.direct_pairs, row.chained_pairs,
            row.identifier_only_pairs) == (6, 2, 1, 3)
    assert np.isclose(row.min_chained_similarity, 0.90)
    assert np.isclose(row.min_identifier_only_similarity, 0.10)
    assert np.isclose(row.min_within_similarity, 0.10)
    free = free_row_groups(toy, S, 0.999).set_index("sample_id")
    assert free.loc[3, "own_infected_in_group"] == 3 and free.loc[3, "own_infected_total"] == 3
    assert np.isclose(free.loc[3, "max_similarity_to_own_infected"], 0.30)
    assert free.loc[4, "group_rows"] == 1 and free.loc[4, "own_infected_total"] == 0


def test_minimum_detectable_difference_formula():
    from scipy import stats
    from src.eval.intervals import minimum_detectable_difference, paired_effect
    rng = np.random.default_rng(3)
    a, b = rng.normal(0.5, 0.1, 20), rng.normal(0.5, 0.1, 20)
    eff = paired_effect(a, b)
    sd = np.std(a - b, ddof=1)
    expected = (stats.t.ppf(0.975, 19) + stats.t.ppf(0.80, 19)) * sd / np.sqrt(20)
    assert np.isclose(eff["mde80"], expected)
    assert np.isclose(minimum_detectable_difference(sd, 20), expected)
    assert eff["mde80"] > eff["ci95"]
    # Power of the two-sided paired t-test at the returned difference.
    noncentrality = expected / (sd / np.sqrt(20))
    critical = stats.t.ppf(0.975, 19)
    power = (1 - stats.nct.cdf(critical, 19, noncentrality)
             + stats.nct.cdf(-critical, 19, noncentrality))
    assert abs(power - 0.80) < 0.005


def test_labels_follow_the_identifier_suffix():
    from src.audit.family_checks import naming, nearest_neighbour_agreement
    report = naming(HERO["design_id"], HERO["y"])
    assert report["label_follows_suffix"]
    assert report["rows_with_host_identifier"] == int((HERO["y"] == 0).sum())
    per_family, nn = nearest_neighbour_agreement(SIM, HERO["family"], HERO["y"])
    assert per_family.n_rows.sum() == len(HERO["y"])
    same = 0
    for i in range(len(HERO["y"])):
        row = SIM[i].copy()
        row[i] = -np.inf
        same += int(HERO["family"][int(row.argmax())] == HERO["family"][i])
    assert nn["rows_with_nearest_in_same_family"] == same
    assert len(nn["rows_with_nearest_in_other_family"]) == len(HERO["y"]) - same


def test_checksum_list_matches_config():
    listed = dict(reversed(line.split()) for line in
                  (ROOT / "data/raw/CHECKSUMS.txt").read_text().splitlines() if line.strip())
    pinned = {f"{s['name']}.tar.gz": s["sha256"] for s in CFG["data"]["sources"]}
    pinned.update({f["name"]: f["sha256"] for f in CFG["independent"]["files"]})
    assert listed == pinned


def test_validation_threshold_maximizes_macro_f1_and_prefers_one_half():
    from src.analysis.cv_analysis import validation_threshold
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0.10, 0.30, 0.20, 0.60, 0.70, 0.90])
    best = validation_threshold(y, p)
    scores = {c: f1_score(y, (p >= c).astype(int), average="macro")
              for c in (0.15, 0.25, 0.45, 0.5, 0.65, 0.8)}
    assert np.isclose(f1_score(y, (p >= best).astype(int), average="macro"), max(scores.values()))
    # Separable scores: every candidate between the classes is optimal, and
    # the rule returns the one closest to 0.5.
    y2 = np.array([0, 0, 1, 1])
    p2 = np.array([0.05, 0.10, 0.80, 0.95])
    assert validation_threshold(y2, p2) == 0.5
    assert validation_threshold(np.array([0, 1]), np.array([0.7, 0.7])) == 0.5


def test_benjamini_hochberg_adjustment():
    from src.eval.intervals import benjamini_hochberg
    p = np.array([0.01, 0.04, 0.03, 0.20])
    adjusted = benjamini_hochberg(p)
    assert np.allclose(adjusted, [0.04, 4 * 0.04 / 3, 4 * 0.04 / 3, 0.20])
    assert (adjusted >= p).all() and (adjusted <= 1).all()


def test_bootstrap_weights_resample_whole_units():
    from src.analysis.cv_analysis import unit_weights
    units = np.array([5, 5, 5, 9, 2, 2])
    W = unit_weights(units, np.random.default_rng(0), 200)
    assert W.shape == (200, 6)
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 1] == W[:, 2]).all() and (W[:, 4] == W[:, 5]).all()
    # Every replicate draws as many units as there are units.
    assert (W[:, 0] + W[:, 3] + W[:, 4] == 3).all()


def test_module_features_ignore_names_and_comments():
    from src.independent.rtl_features import features
    source = """
    // counter with enable
    module counter(input clk, input en, output reg [3:0] q);
      always @(posedge clk) begin
        if (en) q <= q + 4'd1;  /* increment */
      end
    endmodule
    """
    renamed = (source.replace("counter", "block_a").replace("clk", "sig_one")
               .replace("en)", "sig_two)").replace("input en", "input sig_two")
               .replace(" q", " sig_three").replace("counter with enable", "trojan trigger"))
    assert np.array_equal(features(source), features(renamed))
    assert not np.array_equal(features(source), features(source.replace("q + 4'd1", "q")))
