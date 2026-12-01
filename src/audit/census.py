"""Model-free structural census of the HERO release.

Writes results/census/*.json and *.csv:
  duplicates.json            exact and near-duplicate counts
  components.csv             similarity components and P4 groups per threshold
  component_chaining.csv     within-group similarity of the P4 groups
  group_structure.csv        size and label distribution of the P4 groups and
                             the split of within-group pairs into direct
                             near-duplicate pairs, pairs joined by a chain,
                             and pairs joined only by a design identifier
  group_structure_by_group.csv
                             the same quantities for every P4 group
  free_row_groups.csv        the P4 group of every Trojan-free row and the
                             infected variants of its family in that group
  label_structure.csv        nearest-neighbour structure of Trojan-free rows
  representation_sensitivity.csv
                             grouping under alternative scalings and similarities
  p1_contamination.csv       cross-boundary near pairs for the P1 seeds
No model is trained here; every quantity follows from the released table.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import (  # noqa: E402
    cluster_summary,
    connected_similarity_clusters,
    frozen_audit_representation,
    merge_clusters_with_design_identity,
    similarity_matrix,
)
from src.audit.groups import exact_duplicate_groups  # noqa: E402
from src.audit.representations import euclidean_matched_similarity, representation  # noqa: E402
from src.data.load import load_hero  # noqa: E402
from src.splits.protocols import p1_random  # noqa: E402

THRESHOLDS = [0.99, 0.999, 0.9995, 0.9999]


def duplicate_counts(hero, S, thresholds):
    X = hero["X"]
    filled = np.where(np.isnan(X), -1.0, X)
    _, inverse, counts = np.unique(filled, axis=0, return_inverse=True,
                                   return_counts=True)
    inverse = inverse.ravel()
    pairs = []
    for g in np.where(counts > 1)[0]:
        idx = np.where(inverse == g)[0]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                pairs.append((int(idx[a]), int(idx[b])))
    d, y = hero["design_id"], hero["y"]
    groups_gt2 = []
    for g in np.where(counts > 2)[0]:
        idx = np.where(inverse == g)[0]
        groups_gt2.append({"size": int(len(idx)),
                           "designs": sorted(set(d[idx].tolist()))})
    iu = np.triu_indices(len(y), 1)
    near = {f"{t:g}": int((S[iu] >= t).sum()) for t in thresholds}
    return {
        "n_rows": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_rows_with_missing_values": int(np.isnan(X).any(axis=1).sum()),
        "n_distinct_feature_vectors": int(len(counts)),
        "exact_duplicate_pairs": len(pairs),
        "exact_pairs_different_design_id": int(sum(d[i] != d[j] for i, j in pairs)),
        "exact_pairs_different_label": int(sum(y[i] != y[j] for i, j in pairs)),
        "exact_groups_larger_than_two": sorted(groups_gt2, key=lambda r: -r["size"]),
        "near_duplicate_pairs": near,
    }


def components_table(hero, S, thresholds):
    rows, chain_rows = [], []
    y, fam = hero["y"], hero["family"]
    for t in thresholds:
        comp = connected_similarity_clusters(S, t)
        merged = merge_clusters_with_design_identity(comp, hero["design_id"])
        cs, ms = cluster_summary(comp, y), cluster_summary(merged, y)
        fam_per_group = [len(set(fam[merged == g])) for g in np.unique(merged)]
        neg_per_group = np.bincount(merged[y == 0], minlength=merged.max() + 1)
        rows.append({
            "threshold": t,
            "n_components": cs["n_clusters"],
            "n_p4_groups": ms["n_clusters"],
            "largest_group_rows": ms["largest_cluster_rows"],
            "n_singleton_groups": ms["n_singletons"],
            "n_mixed_label_groups": ms["n_mixed_label_clusters"],
            "n_groups_with_trojan_free": int((neg_per_group > 0).sum()),
            "n_groups_spanning_families": int(sum(f > 1 for f in fam_per_group)),
        })
        # Chaining: minimum within-group similarity of the largest groups.
        sizes = np.bincount(merged)
        for g in np.argsort(-sizes)[:5]:
            idx = np.where(merged == g)[0]
            if len(idx) < 2:
                continue
            sub = S[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]
            chain_rows.append({
                "threshold": t, "group_rank": int(list(np.argsort(-sizes)).index(g)) + 1,
                "rows": int(len(idx)),
                "families": ";".join(sorted(set(fam[idx].tolist()))),
                "n_trojan_free": int((y[idx] == 0).sum()),
                "min_within_similarity": float(sub.min()),
                "share_within_pairs_below_threshold": float((sub < t).mean()),
            })
    return pd.DataFrame(rows), pd.DataFrame(chain_rows)


def group_structure(hero, S, thresholds):
    """Size and label distribution of the P4 groups and the composition of
    their within-group pairs.

    A P4 group is a union of similarity components that share a design
    identifier. Every pair of rows in one group falls in exactly one class:
      direct           similarity at or above the threshold;
      chained          same similarity component, similarity below the
                       threshold (joined through a chain of direct pairs);
      identifier-only  different similarity components (joined only because
                       the group shares a design identifier).
    The lowest similarity is reported for the chained and the identifier-only
    pairs separately."""
    y, fam, design = hero["y"], hero["family"], hero["design_id"]
    summary, per_group = [], []
    for t in thresholds:
        pure = connected_similarity_clusters(S, t)
        merged = merge_clusters_with_design_identity(pure, design)
        sizes = np.bincount(merged)
        totals = {"pairs": 0, "direct": 0, "chained": 0, "identifier_only": 0}
        lowest = {"chained": np.nan, "identifier_only": np.nan, "within": np.nan}
        rows_all_direct = 0
        kinds = {"free_only": 0, "infected_only": 0, "mixed": 0}
        groups_with_chain = rows_in_groups_with_chain = 0
        for g in np.unique(merged):
            idx = np.where(merged == g)[0]
            n_free = int((y[idx] == 0).sum())
            n_inf = int(len(idx) - n_free)
            kind = "mixed" if n_free and n_inf else ("free_only" if n_free else "infected_only")
            kinds[kind] += 1
            sub = S[np.ix_(idx, idx)]
            iu = np.triu_indices(len(idx), 1)
            sim = sub[iu]
            pairs = int(len(sim))
            same_component = (pure[idx][:, None] == pure[idx][None, :])[iu]
            is_direct = sim >= t
            is_chained = same_component & ~is_direct
            is_identifier = ~same_component
            assert not (is_identifier & is_direct).any()
            off = sub + np.where(np.eye(len(idx), dtype=bool), np.inf, 0.0)
            all_direct = int((off.min(axis=1) >= t).sum()) if pairs else 0
            totals["pairs"] += pairs
            totals["direct"] += int(is_direct.sum())
            totals["chained"] += int(is_chained.sum())
            totals["identifier_only"] += int(is_identifier.sum())
            rows_all_direct += all_direct
            low = {"within": float(sim.min()) if pairs else np.nan,
                   "chained": float(sim[is_chained].min()) if is_chained.any() else np.nan,
                   "identifier_only": (float(sim[is_identifier].min())
                                       if is_identifier.any() else np.nan)}
            for k, v in low.items():
                lowest[k] = float(np.nanmin([lowest[k], v])) if not np.isnan(v) else lowest[k]
            if is_chained.any():
                groups_with_chain += 1
                rows_in_groups_with_chain += int(len(idx))
            per_group.append({
                "threshold": t, "group": int(g), "rows": int(len(idx)),
                "n_trojan_free": n_free, "n_infected": n_inf,
                "families": ";".join(sorted(set(fam[idx].tolist()))),
                "within_pairs": pairs, "direct_pairs": int(is_direct.sum()),
                "chained_pairs": int(is_chained.sum()),
                "identifier_only_pairs": int(is_identifier.sum()),
                "min_within_similarity": low["within"],
                "min_chained_similarity": low["chained"],
            })
        assert totals["direct"] + totals["chained"] + totals["identifier_only"] == totals["pairs"]
        share = (lambda k: totals[k] / totals["pairs"] if totals["pairs"] else np.nan)
        summary.append({
            "threshold": t,
            "n_groups": int(len(sizes)),
            "n_singleton_groups": int((sizes == 1).sum()),
            "n_groups_2_to_9": int(((sizes >= 2) & (sizes <= 9)).sum()),
            "n_groups_10_to_49": int(((sizes >= 10) & (sizes <= 49)).sum()),
            "n_groups_50_plus": int((sizes >= 50).sum()),
            "median_group_rows": float(np.median(sizes)),
            "largest_group_rows": int(sizes.max()),
            "n_free_only_groups": kinds["free_only"],
            "n_infected_only_groups": kinds["infected_only"],
            "n_mixed_label_groups": kinds["mixed"],
            "within_pairs": totals["pairs"],
            "direct_pairs": totals["direct"],
            "chained_pairs": totals["chained"],
            "identifier_only_pairs": totals["identifier_only"],
            "share_direct_pairs": share("direct"),
            "share_chained_pairs": share("chained"),
            "share_identifier_only_pairs": share("identifier_only"),
            "min_within_similarity": lowest["within"],
            "min_chained_similarity": lowest["chained"],
            "min_identifier_only_similarity": lowest["identifier_only"],
            "n_groups_with_chained_pairs": groups_with_chain,
            "rows_in_groups_with_chained_pairs": rows_in_groups_with_chain,
            "rows_with_all_group_mates_direct": rows_all_direct,
        })
    return pd.DataFrame(summary), pd.DataFrame(per_group)


def free_row_groups(hero, S, threshold):
    """Where each Trojan-free row sits relative to the infected variants of its
    own family: how many of them share its P4 group, how many infected rows of
    other families the group holds, the highest similarity between the row
    and an infected variant of its family, and the number of rows of its group
    to which it is joined only by a shared design identifier."""
    y, fam, design = hero["y"], hero["family"], hero["design_id"]
    pure = connected_similarity_clusters(S, threshold)
    merged = merge_clusters_with_design_identity(pure, design)
    rows = []
    for r in np.where(y == 0)[0]:
        in_group = merged == merged[r]
        own = (fam == fam[r]) & (y == 1)
        rows.append({
            "threshold": threshold, "sample_id": int(r), "design_id": design[r],
            "family": fam[r], "group": int(merged[r]), "group_rows": int(in_group.sum()),
            "own_infected_total": int(own.sum()),
            "own_infected_in_group": int((in_group & own).sum()),
            "other_infected_in_group": int((in_group & ~own & (y == 1)).sum()),
            "identifier_only_group_mates": int((in_group & (pure != pure[r])).sum()),
            "max_similarity_to_own_infected": float(S[r, own].max()) if own.any() else np.nan,
        })
    return pd.DataFrame(rows)


def label_structure(hero, S, threshold):
    y, fam, d = hero["y"], hero["family"], hero["design_id"]
    comp = merge_clusters_with_design_identity(
        connected_similarity_clusters(S, threshold), d)
    rows = []
    for i in np.where(y == 0)[0]:
        s = S[i].copy()
        s[i] = -np.inf
        j = int(np.argmax(s))
        same = comp == comp[i]
        rows.append({
            "sample_id": int(i), "design_id": d[i], "family": fam[i],
            "nearest_neighbour_similarity": float(s[j]),
            "nearest_neighbour_label": int(y[j]),
            "nearest_neighbour_same_family": bool(fam[j] == fam[i]),
            "n_neighbours_at_threshold": int((s >= threshold).sum()),
            "n_infected_neighbours_at_threshold": int(((s >= threshold) & (y == 1)).sum()),
            "group_rows": int(same.sum()),
            "group_trojan_free_rows": int((same & (y == 0)).sum()),
        })
    return pd.DataFrame(rows)


def representations(X):
    return {name: representation(X, name)
            for name in ("zscore", "raw", "log1p_zscore", "rank_zscore")}


def groups_from_adjacency(adj, design_id):
    adj = adj.copy()
    np.fill_diagonal(adj, True)
    _, comp = connected_components(csr_matrix(adj.astype(np.uint8)), directed=False)
    return merge_clusters_with_design_identity(comp, design_id)


def representation_sensitivity(hero, thresholds, seeds):
    reps = representations(hero["X"])
    base_S = cosine_similarity(reps["zscore"])
    iu = np.triu_indices(len(hero["y"]), 1)
    rows = []
    splits = [p1_random(hero["y"], s) for s in seeds]
    for t in thresholds:
        base_adj = base_S >= t
        base_groups = groups_from_adjacency(base_adj, hero["design_id"])
        variants = {}
        for name, Z in reps.items():
            variants[f"cosine_{name}"] = cosine_similarity(Z) >= t
        # Euclidean distance on the z-score representation, with the radius
        # chosen so that the edge count equals the cosine edge count.
        S_euc, t_euc = euclidean_matched_similarity(reps["zscore"], t)
        variants["euclidean_zscore_matched_edges"] = S_euc >= t_euc
        for name, adj in variants.items():
            groups = groups_from_adjacency(adj, hero["design_id"])
            s = cluster_summary(groups, hero["y"])
            contaminated = []
            for tr, _, te in splits:
                contaminated.append(float(adj[np.ix_(te, tr)].any(axis=1).mean()))
            rows.append({
                "threshold": t, "variant": name,
                "n_edges": int(adj[iu].sum()),
                "n_groups": s["n_clusters"],
                "largest_group_rows": s["largest_cluster_rows"],
                "n_mixed_label_groups": s["n_mixed_label_clusters"],
                "ari_vs_cosine_zscore": float(adjusted_rand_score(base_groups, groups)),
                "p1_test_rows_with_neighbour_mean_share": float(np.mean(contaminated)),
            })
    return pd.DataFrame(rows)


def p1_contamination(hero, S, seeds, threshold):
    rows = []
    for s in seeds:
        tr, va, te = p1_random(hero["y"], s)
        cross = S[np.ix_(te, tr)] >= threshold
        rows.append({"seed": s, "threshold": threshold, "n_test": int(len(te)),
                     "cross_pairs": int(cross.sum()),
                     "test_rows_with_train_neighbour": int(cross.any(axis=1).sum())})
    return pd.DataFrame(rows)


def graph_census(cfg, seeds, threshold):
    """Duplicates and random-fold contamination of the PT1721 graphs in the
    node-type histogram representation used by the edge-blind baseline."""
    from sklearn.model_selection import StratifiedKFold
    from src.data.load import graph_type_histogram, load_pt1721

    rows = []
    for name in ("pt1721_ast", "pt1721_dfg"):
        ds = load_pt1721(ROOT / cfg["data"]["extracted"][name], name)
        H = graph_type_histogram(ds["graphs"], ds["vocab"])
        Z = (H - H.mean(0)) / (H.std(0) + 1e-12)
        S = cosine_similarity(Z)
        np.fill_diagonal(S, 1.0)
        iu = np.triu_indices(len(H), 1)
        _, counts = np.unique(H, axis=0, return_counts=True)
        shares = []
        for seed in seeds:
            folds = StratifiedKFold(5, shuffle=True, random_state=seed).split(H, ds["y"])
            hit = np.zeros(len(H), dtype=bool)
            for tr, te in folds:
                hit[te] = (S[np.ix_(te, tr)] >= threshold).any(axis=1)
            shares.append(hit.mean())
        rows.append({"dataset": name, "n_graphs": int(len(H)),
                     "n_free": int((ds["y"] == 0).sum()),
                     "n_families": int(len(set(ds["family"]))),
                     "distinct_histograms": int(len(counts)),
                     "exact_duplicate_pairs": int(sum(c * (c - 1) // 2 for c in counts)),
                     "near_pairs": int((S[iu] >= threshold).sum()),
                     "p1_test_share_with_neighbour": float(np.mean(shares))})
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    out = ROOT / "results/census"
    out.mkdir(parents=True, exist_ok=True)
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    Xs, _ = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    primary = float(cfg["splits"]["p4_primary_threshold"])

    dup = duplicate_counts(hero, S, THRESHOLDS)
    exact_groups = exact_duplicate_groups(hero["X"], hero["design_id"])
    dup["exact_duplicate_groups_after_design_union"] = int(len(np.unique(exact_groups)))
    with open(out / "duplicates.json", "w") as f:
        json.dump(dup, f, indent=2)
    comp, chain = components_table(hero, S, THRESHOLDS)
    comp.to_csv(out / "components.csv", index=False)
    chain.to_csv(out / "component_chaining.csv", index=False)
    structure, by_group = group_structure(hero, S, [0.999, 0.9995, 0.9999])
    structure.to_csv(out / "group_structure.csv", index=False)
    by_group.to_csv(out / "group_structure_by_group.csv", index=False)
    free_row_groups(hero, S, primary).to_csv(out / "free_row_groups.csv", index=False)
    label_structure(hero, S, primary).to_csv(out / "label_structure.csv", index=False)
    representation_sensitivity(hero, [0.999, 0.9995, 0.9999], cfg["seeds"]).to_csv(
        out / "representation_sensitivity.csv", index=False)
    pd.concat([p1_contamination(hero, S, cfg["seeds"], t) for t in THRESHOLDS]).to_csv(
        out / "p1_contamination.csv", index=False)
    graph_census(cfg, cfg["cv"]["repetitions"], primary).to_csv(
        out / "graph_census.csv", index=False)
    print(json.dumps({k: dup[k] for k in ("n_distinct_feature_vectors",
                                          "exact_duplicate_pairs",
                                          "near_duplicate_pairs")}, indent=1))


if __name__ == "__main__":
    main()
