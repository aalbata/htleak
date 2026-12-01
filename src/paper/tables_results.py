"""Result tables and numbers for the article, and additional detail tables.

Called by make_tables.py, which supplies `put(key, value)` for numbers and
`write_table(name, lines)` for table bodies.
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "results"
MODEL = {"logreg": "LR", "rf": "RF", "xgb": "XGBoost", "mlp": "MLP", "gcn": "GCN",
         "gat": "GAT", "meanpool_mlp": "Hist.\\ MLP", "gb": "GB", "knn": "KNN",
         "svm": "SVM", "lr": "LR"}
TAB_MODELS = ["logreg", "rf", "xgb", "mlp"]
COMP = {"P1": "P1 rows", "PX": "PX exact duplicates", "P2": "P2 design identifiers",
        "P4_0p9999": r"P4, $\tau=0.9999$", "P4_0p9995": r"P4, $\tau=0.9995$",
        "P4_0p999": r"P4, $\tau=0.999$", "P3": "P3 family holdout",
        "P4log_0p999": r"P4 on log features", "P4rank_0p999": r"P4 on rank features",
        "P4raw_0p999": r"P4 on raw features", "P4euc_0p999": r"P4 on Euclidean distance"}
ORDER = ["P1", "PX", "P2", "P4_0p9999", "P4_0p9995", "P4_0p999", "P3"]
SENS = ["P4log_0p999", "P4rank_0p999", "P4raw_0p999", "P4euc_0p999"]


def family_label(name):
    """Family name as printed in the article (upper case)."""
    return str(name).upper()


def f3(x):
    return "--" if x is None or pd.isna(x) else f"{x:.3f}"


def f1(x):
    return "--" if x is None or pd.isna(x) else f"{x:.1f}"


def pct(x):
    return f1(100 * x)


def pv(p):
    if p is None or pd.isna(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def sgn(v, digits=1):
    """Signed number with a typeset minus sign."""
    if v is None or pd.isna(v):
        return "--"
    s = f"{abs(v):.{digits}f}"
    return ("$-$" + s) if round(v, digits) < 0 else s


def join_names(names):
    """'a', 'a and b', or 'a, b, and c'; 'none' for an empty list."""
    if not names:
        return "none"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1]


def cnt(v):
    """Integer count with a typeset thousands separator."""
    return f"{int(round(v)):,}".replace(",", "{,}")


def ci_pp(d, lo, hi):
    return f"{sgn(100 * d)} [{sgn(100 * lo)}, {sgn(100 * hi)}]"


def key(*parts):
    return "_".join(str(p).upper().replace(".", "P").replace("-", "") for p in parts)


# --------------------------------------------------------------- census ----
def census_tables(put, write_table, cfg):
    dup = json.load(open(RES / "census/duplicates.json"))
    comp = pd.read_csv(RES / "census/components.csv").set_index("threshold")
    chain = pd.read_csv(RES / "census/component_chaining.csv")
    lab = pd.read_csv(RES / "census/label_structure.csv")
    p1c = pd.read_csv(RES / "census/p1_contamination.csv")
    sens = pd.read_csv(RES / "census/representation_sensitivity.csv")
    gc = pd.read_csv(RES / "census/graph_census.csv").set_index("dataset")
    ind = json.load(open(RES / "independent/census.json"))
    ind_c = pd.read_csv(RES / "independent/contamination_summary.csv").set_index("protocol")
    con = pd.read_csv(RES / "cv_summary/contamination_summary.csv").set_index("protocol")

    s0 = p1c[(p1c.seed == 0) & (p1c.threshold == 0.999)].iloc[0]
    put("P1S0_CROSS_PAIRS", f"{int(s0.cross_pairs):,}".replace(",", "{,}"))
    put("P1S0_TEST_WITH_TWIN", str(int(s0.test_rows_with_train_neighbour)))
    put("P1S0_TEST", str(int(s0.n_test)))
    g999 = p1c[p1c.threshold == 0.999]
    put("P1_TEST_WITH_TWIN_MIN", str(int(g999.test_rows_with_train_neighbour.min())))
    put("P1_TEST_WITH_TWIN_MAX", str(int(g999.test_rows_with_train_neighbour.max())))
    for t, k in ((0.999, "999"), (0.9995, "9995"), (0.9999, "9999"), (0.99, "99")):
        put(f"COMPONENTS_{k}", str(int(comp.loc[t, "n_components"])))
        put(f"GROUPS_{k}", str(int(comp.loc[t, "n_p4_groups"])))
        put(f"LARGEST_{k}", str(int(comp.loc[t, "largest_group_rows"])))
        put(f"MIXED_{k}", str(int(comp.loc[t, "n_mixed_label_groups"])))
    big = chain[(chain.threshold == 0.999) & (chain.group_rank == 1)].iloc[0]
    put("LARGEST_999_MINSIM", f"{big.min_within_similarity:.2f}")
    put("LARGEST_999_BELOW_PCT", pct(big.share_within_pairs_below_threshold))
    put("LARGEST_999_FAMILIES", " and ".join(f.upper() for f in big.families.split(";")))
    put("FREE_NN_SAME_FAMILY", str(int(lab.nearest_neighbour_same_family.sum())))
    put("FREE_NN_INFECTED", str(int((lab.nearest_neighbour_label == 1).sum())))
    put("FREE_ROWS", str(len(lab)))
    twins = lab[(lab.nearest_neighbour_label == 0) & (lab.nearest_neighbour_similarity >= 1 - 1e-12)]
    put("FREE_ROWS_WITH_FREE_TWIN", str(len(twins)))
    put("FREE_TWIN_FAMILIES", ", ".join(sorted(set(twins.family.str.upper()))))
    put("FREE_TWIN_FAMILY_COUNT", str(len(set(twins.family))))
    s999 = sens[sens.threshold == 0.999].set_index("variant")
    put("SENS_GROUPS_MIN", str(int(s999.n_groups.min())))
    put("SENS_GROUPS_MAX", str(int(s999.n_groups.max())))
    put("SENS_ARI_MIN", f"{s999.ari_vs_cosine_zscore.drop('cosine_zscore').min():.2f}")
    put("SENS_ARI_MAX", f"{s999.ari_vs_cosine_zscore.drop('cosine_zscore').max():.2f}")
    put("SENS_CONTAM_MIN", pct(s999.p1_test_rows_with_neighbour_mean_share.min()))
    put("SENS_CONTAM_MAX", pct(s999.p1_test_rows_with_neighbour_mean_share.max()))
    for p in ORDER + SENS:
        put(f"CONTAM_{key(p)}", pct(con.loc[p, "share_ge_0.999"]))
        put(f"CONTAM99_{key(p)}", pct(con.loc[p, "share_ge_0.99"]))
    put("FREE_SAME_LABEL_P1", pct(con.loc["P1", "free_share_same_label_neighbour"]))

    # Table: release census across the three releases.
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    assert len(man) == dup["n_rows"] and int((man.label == 0).sum()) == len(lab)
    lines = [
        f"HERO table & {dup['n_rows']}/{len(lab)} & {man.family.nunique()} & "
        + f"{dup['n_distinct_feature_vectors']} & {dup['exact_duplicate_pairs']} & "
        + f"{dup['near_duplicate_pairs']['0.999']:,}".replace(",", "{,}") + " & "
        + pct(con.loc["P1", "share_ge_0.999"]) + r" \\",
    ]
    for name, label in (("pt1721_ast", "PT1721 AST"), ("pt1721_dfg", "PT1721 DFG")):
        r = gc.loc[name]
        lines.append(f"{label} & {int(r.n_graphs)}/{int(r.n_free)} & {int(r.n_families)} & "
                     f"{int(r.distinct_histograms)} & {int(r.exact_duplicate_pairs)} & "
                     f"{int(r.near_pairs)} & {pct(r.p1_test_share_with_neighbour)} \\\\")
    lines.append(f"RISC-V and Web3 & {ind['n_files']}/{ind['n_free']} & {ind['n_families']} & "
                 f"{ind['distinct_feature_vectors']} & {ind['exact_feature_duplicate_pairs']} & "
                 f"{ind['near_pairs_at_threshold']} & {pct(ind_c.loc['P1', 'share_ge_0.999'])} \\\\")
    write_table("census", lines)
    put("PT_AST_DISTINCT", str(int(gc.loc["pt1721_ast", "distinct_histograms"])))
    put("PT_DFG_DISTINCT", str(int(gc.loc["pt1721_dfg", "distinct_histograms"])))
    put("PT_AST_CONTAM", pct(gc.loc["pt1721_ast", "p1_test_share_with_neighbour"]))
    put("PT_DFG_CONTAM", pct(gc.loc["pt1721_dfg", "p1_test_share_with_neighbour"]))
    put("IND_FILES", str(ind["n_files"]))
    put("IND_FREE", str(ind["n_free"]))
    put("IND_INFECTED", str(ind["n_infected"]))
    put("IND_FAMILIES", str(ind["n_families"]))
    put("IND_PROJECTS", str(ind["n_projects"]))
    put("IND_FEATURES", str(ind["n_features"]))
    put("IND_DISTINCT", str(ind["distinct_feature_vectors"]))
    put("IND_EXACT_PAIRS", str(ind["exact_feature_duplicate_pairs"]))
    put("IND_BYTE_IDENTICAL", str(ind["byte_identical_files"]))
    put("IND_NN_INFECTED_SAME_FAMILY", str(ind["free_nn_infected_same_family"]))
    put("IND_FLOOR_F1", f3(ind["floor"]["macro_f1"]))
    for p in ["P1", "PX", "P4_0p999", "P3"]:
        put(f"IND_CONTAM_{key(p)}", pct(ind_c.loc[p, "share_ge_0.999"]))
    put("IND_VARIANT_OWN", str(ind["variants_nearest_free_module_is_own"]))


# ------------------------------------------------------- group structure ----
def group_tables(put, write_table, cfg):
    """Structure of the similarity groups and checks of the family names."""
    gs = pd.read_csv(RES / "census/group_structure.csv").set_index("threshold")
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    lines = []
    for t, k in ((0.9999, "9999"), (0.9995, "9995"), (0.999, "999")):
        r = gs.loc[t]
        sizes = [int(r.n_singleton_groups), int(r.n_groups_2_to_9), int(r.n_groups_10_to_49),
                 int(r.n_groups_50_plus)]
        assert sum(sizes) == int(r.n_groups)
        lines.append(" & ".join([
            f"{t:g}", str(int(r.n_groups)), "/".join(str(s) for s in sizes),
            str(int(r.largest_group_rows)),
            f"{int(r.n_free_only_groups)}/{int(r.n_mixed_label_groups)}/"
            f"{int(r.n_infected_only_groups)}",
            cnt(r.within_pairs), pct(r.share_chained_pairs),
            f"{r.min_chained_similarity:.2f}"]) + r" \\")
        put(f"GS_{k}_GROUPS", str(int(r.n_groups)))
        put(f"GS_{k}_SINGLE", str(sizes[0]))
        put(f"GS_{k}_SMALL", str(sizes[1]))
        put(f"GS_{k}_MID", str(sizes[2]))
        put(f"GS_{k}_BIG", str(sizes[3]))
        put(f"GS_{k}_LARGEST", str(int(r.largest_group_rows)))
        put(f"GS_{k}_FREEONLY", str(int(r.n_free_only_groups)))
        put(f"GS_{k}_INFONLY", str(int(r.n_infected_only_groups)))
        put(f"GS_{k}_MIXED", str(int(r.n_mixed_label_groups)))
        put(f"GS_{k}_PAIRS", cnt(r.within_pairs))
        put(f"GS_{k}_DIRECT_PCT", pct(r.share_direct_pairs))
        put(f"GS_{k}_CHAINED_PCT", pct(r.share_chained_pairs))
        put(f"GS_{k}_CHAINMIN", f"{r.min_chained_similarity:.2f}")
        put(f"GS_{k}_MINSIM", f"{r.min_within_similarity:.2f}")
        put(f"GS_{k}_NCHAIN_GROUPS", str(int(r.n_groups_with_chained_pairs)))
        put(f"GS_{k}_IDONLY", str(int(r.identifier_only_pairs)))
        put(f"GS_{k}_IDONLY_PCT", pct(r.share_identifier_only_pairs))
        put(f"GS_{k}_IDONLY_MIN", f"{r.min_identifier_only_similarity:.2f}")
        assert int(r.n_groups) == int(r.n_free_only_groups + r.n_mixed_label_groups
                                      + r.n_infected_only_groups)
        assert int(r.direct_pairs + r.chained_pairs + r.identifier_only_pairs) == int(r.within_pairs)
    write_table("groups", lines)
    # The text states that the lowest within-group similarity at the primary
    # level belongs to a pair joined only by a design identifier.
    r = gs.loc[0.999]
    assert r.min_within_similarity == r.min_identifier_only_similarity < r.min_chained_similarity
    # Position of every Trojan-free row relative to the infected variants of
    # its own family at the primary level.
    frg = pd.read_csv(RES / "census/free_row_groups.csv")
    assert len(frg) == int((man.label == 0).sum())
    share = frg.own_infected_in_group / frg.own_infected_total
    most, out = frg[share > 0.5], frg[share <= 0.02]
    part = frg[(share > 0.02) & (share <= 0.5)]
    put("FRG_MOST", str(len(most)))
    put("FRG_PART", str(len(part)))
    put("FRG_OUT", str(len(out)))
    put("FRG_OUT_ALONE", str(int((out.other_infected_in_group == 0).sum())))
    grouped_elsewhere = out[out.other_infected_in_group > 0]
    put("FRG_OUT_OTHER", str(len(grouped_elsewhere)))
    put("FRG_OUT_OTHER_FAMILIES",
        join_names([family_label(f) for f in sorted(set(grouped_elsewhere.family))]))
    put("FRG_OUT_SIM_MIN", f"{out.max_similarity_to_own_infected.min():.4f}")
    put("FRG_OUT_SIM_MAX", f"{out.max_similarity_to_own_infected.max():.4f}")
    assert (out.own_infected_in_group <= 2).all()
    assert out.max_similarity_to_own_infected.max() < 0.999
    # The text describes the one intermediate row as sharing a group with one
    # of its three variants.
    assert (part.own_infected_in_group == 1).all() and (part.own_infected_total == 3).all()
    assert (frg.groupby("sample_id").size() == 1).all()
    # The text states that every identifier-only pair involves one Trojan-free
    # row, the row whose nearest neighbour lies in another family.
    lone = frg.loc[frg.identifier_only_group_mates.idxmax()]
    assert int(lone.identifier_only_group_mates) == int(r.identifier_only_pairs)
    put("GS_999_IDONLY_ROW_FAMILY", family_label(lone.family))
    put("GS_999_IDONLY_ROW_ID", str(int(lone.sample_id)))
    # Families of which one similarity group holds at least 90% of the rows.
    held = json.load(open(ROOT / "data/manifests/hero_p3_families.json"))["held_out_families"]
    covered = []
    for fam in held:
        g = man[man.family == fam]
        if g.p4_group_0p999.value_counts().iloc[0] / len(g) >= 0.9:
            covered.append(fam)
    put("GS_999_FAM90", str(len(covered)))
    put("GS_999_FAM90_LIST", join_names([family_label(f) for f in sorted(covered)]))

    fc = json.load(open(RES / "census/family_checks.json"))["hero"]
    nm, nn, cat = fc["naming"], fc["nearest_neighbour"], fc["catalogue"]
    assert nm["label_follows_suffix"], "a label does not follow the identifier suffix"
    put("FAMCHK_HOST_ROWS", str(nm["rows_with_host_identifier"]))
    put("FAMCHK_VARIANT_ROWS", str(nm["rows_with_variant_identifier"]))
    put("FAMCHK_NN_SAME", str(nn["rows_with_nearest_in_same_family"]))
    put("FAMCHK_NN_OTHER", str(nn["n_rows"] - nn["rows_with_nearest_in_same_family"]))
    spanning = fc["groups_spanning_families"]
    put("FAMCHK_SPANNING", str(len(spanning)))
    put("FAMCHK_WITHIN", str(int(gs.loc[0.999, "n_groups"]) - len(spanning)))
    put("FAMCHK_SPANNING_LIST", join_names([
        family_label(list(s["families"])[0]) + " with "
        + " and ".join(family_label(f) for f in list(s["families"])[1:])
        for s in spanning]))
    put("FAMCHK_VARIANT_IDS", str(cat["variant_identifiers"]))
    put("FAMCHK_CAT_MATCH", str(cat["variant_identifiers_matching_catalogue"]))
    put("FAMCHK_CAT_OTHER", str(cat["variant_identifiers"]
                                - cat["variant_identifiers_matching_catalogue"]))
    put("FAMCHK_CAT_FAMILIES", str(cat["families_with_a_match"]))
    put("FAMCHK_CAT_ENTRIES", str(cat["catalogue_entries"]))
    in_held = {h: n for h, n in cat["matches_by_host"].items() if h in held}
    put("FAMCHK_CAT_MATCH_HELD", str(sum(in_held.values())))
    put("FAMCHK_CAT_HELD_FAMILIES", str(len(in_held)))
    # The one row whose nearest neighbour lies in another family.
    other = nn["rows_with_nearest_in_other_family"]
    assert len(other) == 1 and int(man.set_index("sample_id").loc[other[0]["row"], "label"]) == 0
    assert other[0]["row"] == int(lone.sample_id), "the two exceptional rows differ"
    put("FAMCHK_NN_OTHER_FAMILY", family_label(other[0]["family"]))
    put("FAMCHK_NN_OTHER_NEAREST", family_label(other[0]["nearest_family"]))
    put("FAMCHK_SPANNING_FREE", str(int(
        man[man.p4_group_0p999.isin([s["group"] for s in spanning]) & (man.label == 0)].shape[0])))
    pt = json.load(open(RES / "census/family_checks.json"))
    assert pt["pt1721_ast"]["naming"]["label_follows_suffix"]
    assert pt["pt1721_dfg"]["naming"]["label_follows_suffix"]


# ------------------------------------------------------ evaluation units ----
def unit_tables(put, write_table, cfg):
    """Independent units behind the intervals and family holdout by family."""
    ev = pd.read_csv(RES / "cv_summary/evaluation_units.csv").set_index("comparator")
    rs = pd.read_csv(RES / "cv_summary/resampling_units.csv").set_index(["unit", "population"])
    prim, fam = "p4_group_0.999", "family"
    put("UNITS_PRIMARY_FREE", str(int(rs.loc[(prim, "all"), "units_with_trojan_free"])))
    put("UNITS_PRIMARY_INF", str(int(rs.loc[(prim, "all"), "units_with_infected"])))
    put("UNITS_PRIMARY_P3_FREE", str(int(rs.loc[(prim, "p3"), "units_with_trojan_free"])))
    put("UNITS_PRIMARY_P3_INF", str(int(rs.loc[(prim, "p3"), "units_with_infected"])))
    put("UNITS_FAMILY_FREE", str(int(rs.loc[(fam, "all"), "units_with_trojan_free"])))
    put("UNITS_FAMILY_P3_FREE", str(int(rs.loc[(fam, "p3"), "units_with_trojan_free"])))
    put("UNITS_FAMILY_INF", str(int(rs.loc[(fam, "all"), "units_with_infected"])))
    put("UNITS_FAMILY_P3_INF", str(int(rs.loc[(fam, "p3"), "units_with_infected"])))
    n_all, f_all = int(ev.loc["P1", "n_rows"]), int(ev.loc["P1", "n_trojan_free_rows"])
    n_p3, f_p3 = int(ev.loc["P3", "n_rows"]), int(ev.loc["P3", "n_trojan_free_rows"])
    put("HERO_FREE_PCT", pct(f_all / n_all))
    put("P3_FREE_ROWS", str(f_p3))
    put("P3_FREE_PCT", pct(f_p3 / n_p3))
    for comp in ev.index:
        put(f"EVUNITS_{key(comp)}", str(int(ev.loc[comp, "n_units"])))
        put(f"EVUNITS_FREE_{key(comp)}", str(int(ev.loc[comp, "units_with_trojan_free"])))

    fo = pd.read_csv(RES / "cv_summary/p3_family_outcomes.csv")
    fo = fo[fo.protocol == "P3"]
    lines = []
    for family in sorted(fo.family.unique()):
        g = fo[fo.family == family].set_index("model")
        first = g.iloc[0]
        cells = [family_label(family), str(int(first.n_rows)), str(int(first.n_trojan_free))]
        for m in TAB_MODELS:
            r = g.loc[m]
            cells.append("" if r.trojan_free_predictions == 0 else
                         f"{int(r.trojan_free_correct)}/{int(r.trojan_free_predictions)}")
            cells.append(pct(r.infected_recall))
        lines.append(" & ".join(cells) + r" \\")
    write_table("family", lines)
    put("FO_CELLS", str(len(fo)))
    put("FO_ALL_INFECTED", str(int((fo.predicted_infected_share == 1.0).sum())))
    put("FO_ALL_FREE", str(int((fo.predicted_infected_share == 0.0).sum())))
    put("FO_FREE_TOTAL", str(int(fo.trojan_free_predictions.sum())))
    put("FO_FREE_CORRECT", str(int(fo.trojan_free_correct.sum())))
    wholesale = fo[fo.infected_recall < 0.5]
    put("FO_FREE_CORRECT_WHOLESALE", str(int(wholesale.trojan_free_correct.sum())))
    put("FO_FREE_REPS", str(int(fo.n_reps.iloc[0])))
    assert fo.n_reps.nunique() == 1


# ----------------------------------------------------------- comparators ----
def comparator_tables(put, write_table, cfg):
    pts = pd.read_csv(RES / "cv_summary/pooled_metrics.csv")
    con = pd.read_csv(RES / "cv_summary/contrasts_vs_p1.csv")
    cont = pd.read_csv(RES / "cv_summary/contamination_summary.csv").set_index("protocol")
    groups = pd.read_csv(RES / "cv/comparator_groups.csv")
    # Mean size of the training pool of a test row; equal for all row and group
    # folds of the primary comparators, larger under family holdout.
    for p in ORDER:
        if p != "P3":
            assert round(cont.loc[p, "mean_training_pool"]) == round(cont.loc["P1", "mean_training_pool"])
    put("POOL_P1", f"{cont.loc['P1', 'mean_training_pool']:.0f}")
    put("POOL_P3", f"{cont.loc['P3', 'mean_training_pool']:.0f}")
    # Trojan-free test rows that keep a training neighbour under family holdout.
    free_ngh = cont.loc["P3", "free_share_ge_0.999"] * cont.loc["P3", "free_rows_tested"]
    assert abs(free_ngh - round(free_ngh)) < 1e-9
    put("P3_FREE_NEIGHBOUR", str(int(round(free_ngh))))
    assert cont.loc["P3", "free_share_same_label_neighbour"] == 0
    prim = pts[(pts.unit == "p4_group_0.999")]

    def level(p, model, metric, rule="fixed"):
        pop = "p3" if p == "P3" else "all"
        r = prim[(prim.protocol == p) & (prim.model == model) & (prim.threshold_rule == rule)
                 & (prim.population == pop)].iloc[0]
        return r[metric], r[f"{metric}_lo"], r[f"{metric}_hi"]

    def contrast(p, model, metric, unit="p4_group_0.999", rule="fixed"):
        pop = "p3" if p == "P3" else "all"
        return con[(con.unit == unit) & (con.population == pop) & (con.comparator == p)
                   & (con.model == model) & (con.metric == metric)
                   & (con.threshold_rule == rule)].iloc[0]

    n_rows = len(groups)
    n_heldout = int(len(json.load(open(ROOT / "data/manifests/hero_p3_families.json"))
                        ["held_out_families"]))
    ngroups = {"P1": n_rows, "P3": n_heldout}
    for p in ["PX", "P2", "P4_0p9999", "P4_0p9995", "P4_0p999"] + SENS:
        ngroups[p] = int(groups[f"group_{p}"].nunique())
    ev = pd.read_csv(RES / "cv_summary/evaluation_units.csv").set_index("comparator")
    for p in ORDER + SENS:
        assert int(ev.loc[p, "n_units"]) == ngroups[p], p
    lines = []
    for p in ORDER + SENS:
        if p == SENS[0]:
            lines.append(r"\midrule")
        cells = [COMP[p], str(ngroups[p]), str(int(ev.loc[p, "units_with_trojan_free"])),
                 pct(cont.loc[p, "share_ge_0.999"])]
        for m in TAB_MODELS:
            v, lo, hi = level(p, m, "macro_f1")
            cells.append(f"{f3(v)}")
        for m in TAB_MODELS:
            if p == "P1":
                cells.append("")
            else:
                c = contrast(p, m, "macro_f1")
                star = r"$^{\ast}$" if (not pd.isna(c.p_bh) and c.p_bh < 0.05) else ""
                cells.append(sgn(100 * c.diff_p1_minus_comparator) + star)
        lines.append(" & ".join(cells) + r" \\")
    write_table("comparators", lines)

    # Numbers for the text: levels and contrasts.
    for p in ORDER + SENS:
        for m in TAB_MODELS:
            for metric, tag in (("macro_f1", "F1"), ("roc_auc", "AUC"),
                                ("balanced_accuracy", "BA"), ("recall_free", "RECFREE"),
                                ("pr_auc_free", "APFREE")):
                v, lo, hi = level(p, m, metric)
                put(f"{tag}_{key(p)}_{key(m)}", f3(v))
                if metric == "recall_free":
                    put(f"RECFREEPCT_{key(p)}_{key(m)}", pct(v))
                put(f"{tag}CI_{key(p)}_{key(m)}", f"[{f3(lo)}, {f3(hi)}]")
                if metric in ("macro_f1", "balanced_accuracy"):
                    v2, lo2, hi2 = level(p, m, metric, "validation")
                    put(f"{tag}VAL_{key(p)}_{key(m)}", f3(v2))
                    put(f"{tag}VALCI_{key(p)}_{key(m)}", f"[{f3(lo2)}, {f3(hi2)}]")
            if p != "P1":
                for metric, tag in (("macro_f1", "DF1"), ("roc_auc", "DAUC"),
                                    ("balanced_accuracy", "DBA")):
                    c = contrast(p, m, metric)
                    put(f"{tag}_{key(p)}_{key(m)}", sgn(100 * c.diff_p1_minus_comparator))
                    put(f"{tag}CI_{key(p)}_{key(m)}",
                        f"[{sgn(100 * c.diff_lo)}, {sgn(100 * c.diff_hi)}]")
                    put(f"{tag}P_{key(p)}_{key(m)}", pv(c.p_bh) if metric in
                        ("macro_f1", "roc_auc", "balanced_accuracy") else pv(c.p_boot))
                    cf = contrast(p, m, metric, unit="family")
                    put(f"{tag}FAMCI_{key(p)}_{key(m)}",
                        f"[{sgn(100 * cf.diff_lo)}, {sgn(100 * cf.diff_hi)}]")
    recall_p3 = [level("P3", m, "recall_free")[0] for m in TAB_MODELS]
    put("RECFREEPCT_P3_MIN", pct(min(recall_p3)))
    put("RECFREEPCT_P3_MAX", pct(max(recall_p3)))
    # P1 levels on the P3 population for the family-holdout contrast.
    for m in TAB_MODELS:
        r = prim[(prim.protocol == "P1") & (prim.model == m) & (prim.threshold_rule == "fixed")
                 & (prim.population == "p3")].iloc[0]
        put(f"F1_P1P3POP_{key(m)}", f3(r.macro_f1))
        put(f"AUC_P1P3POP_{key(m)}", f3(r.roc_auc))
    from src.eval.floors import all_infected_floor as _fl
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    heldfam = json.load(open(ROOT / "data/manifests/hero_p3_families.json"))["held_out_families"]
    floor = {"all": _fl(man.label)["macro_f1"],
             "p3": _fl(man[man.family.isin(heldfam)].label)["macro_f1"]}
    above, total = 0, 0
    for p in ORDER[1:]:
        for m in TAB_MODELS:
            v, lo, hi = level(p, m, "macro_f1")
            total += 1
            above += int(lo > floor["p3" if p == "P3" else "all"])
    put("GROUPED_ABOVE_COUNT", str(above))
    put("GROUPED_TOTAL", str(total))
    above_val = [(p, m) for p in ORDER[1:] for m in TAB_MODELS
                 if level(p, m, "macro_f1", "validation")[1] > floor["p3" if p == "P3" else "all"]]
    put("GROUPED_ABOVE_VAL", str(len(above_val)))
    gnames = {"PX": "exact-duplicate grouping", "P2": "identifier grouping",
              "P4_0p9999": "P4 at $\\tau=0.9999$", "P4_0p9995": "P4 at $\\tau=0.9995$",
              "P4_0p999": "P4 at $\\tau=0.999$", "P3": "family holdout"}
    put("GROUPED_ABOVE_VAL_LIST", ", ".join(f"{MODEL[m]} under {gnames[p]}" for p, m in above_val))
    sens_above = sum(level(p, m, "macro_f1")[1] > floor["all"] for p in SENS for m in TAB_MODELS)
    put("SENS_ABOVE_FIXED", str(int(sens_above)))
    simfam = ["P4_0p9999", "P4_0p9995", "P4_0p999", "P3"]
    for rule in ("fixed", "validation"):
        n = sum(level(p, m, "macro_f1", rule)[1] > floor["p3" if p == "P3" else "all"]
                for p in simfam for m in TAB_MODELS)
        put(f"SIMFAM_ABOVE_{rule.upper()}", str(int(n)))
    put("SIMFAM_TOTAL", str(len(simfam) * len(TAB_MODELS)))
    p1_val = [MODEL[m] for m in TAB_MODELS
              if level("P1", m, "macro_f1", "validation")[1] > floor["all"]]
    put("P1_ABOVE_VAL_LIST", " and ".join(p1_val) if p1_val else "no model")
    p3u = pts[(pts.protocol == "P3") & (pts.population == "p3")]
    put("UNITS_PRIMARY_P3", str(int(p3u[p3u.unit == "p4_group_0.999"].n_units.iloc[0])))
    put("UNITS_FAMILY_P3", str(int(p3u[p3u.unit == "family"].n_units.iloc[0])))
    put("FREE_PREV_P3", f3((man[man.family.isin(heldfam)].label == 0).mean()))
    fam_pts = pts[(pts.unit == "family") & (pts.threshold_rule == "fixed")]
    above_fam = 0
    for p in ORDER[1:]:
        pop = "p3" if p == "P3" else "all"
        for m in TAB_MODELS:
            r = fam_pts[(fam_pts.protocol == p) & (fam_pts.model == m)
                        & (fam_pts.population == pop)].iloc[0]
            above_fam += int(r.macro_f1_lo > floor[pop])
    put("GROUPED_ABOVE_COUNT_FAM", str(above_fam))
    p1_above = [MODEL[m] for m in TAB_MODELS if level("P1", m, "macro_f1")[1] > floor["all"]]
    put("P1_ABOVE_LIST", " and ".join(p1_above) if p1_above else "no model")
    put("P1_ABOVE_N", str(len(p1_above)))
    vals = [level(p, m, "macro_f1")[0] for p in ORDER for m in ("logreg", "mlp")]
    put("LRMLP_F1_MIN", f3(min(vals)))
    put("LRMLP_F1_MAX", f3(max(vals)))
    for p, tag in (("P4_0p999", "P4"), ("P3", "P3")):
        put(f"VALMAX_{tag}", f3(max(level(p, m, "macro_f1", "validation")[0] for m in TAB_MODELS)))
    thr = pd.read_csv(RES / "cv_summary/validation_thresholds.csv")
    for (p, m), g in thr.groupby(["protocol", "model"]):
        put(f"VALTHR_{key(p)}_{key(m)}", f"{g.val_threshold.median():.3f}")
    sig = con[(con.unit == "p4_group_0.999") & (con.threshold_rule == "fixed")
              & con.p_bh.notna()]
    names = {"PX": "exact-duplicate grouping", "P2": "identifier grouping",
             "P4_0p999": "P4 at $\\tau=0.999$", "P4_0p9995": "P4 at $\\tau=0.9995$",
             "P4_0p9999": "P4 at $\\tau=0.9999$", "P3": "family holdout"}
    s1 = sig[(sig.metric == "macro_f1") & (sig.p_bh < 0.05)]
    s1 = s1.assign(o=s1.comparator.map({k: i for i, k in enumerate(ORDER)}))
    s1 = s1.assign(mo=s1.model.map({m: i for i, m in enumerate(TAB_MODELS)}))
    items = [f"{MODEL[r.model]} under {names[r.comparator]}"
             for r in s1.sort_values(["o", "mo"]).itertuples()]
    put("SIG_F1_LIST", ", ".join(items[:-1]) + (", and " if len(items) > 2 else " and ")
        + items[-1] if len(items) > 1 else (items[0] if items else "none"))
    a1 = sig[(sig.metric == "roc_auc")]
    put("MINP_AUC", pv(a1.p_bh.min()))
    put("N_AUC_CI_EXCL0", str(int(((a1.diff_lo > 0) | (a1.diff_hi < 0)).sum())))
    for metric, tag in (("macro_f1", "F1"), ("roc_auc", "AUC"), ("balanced_accuracy", "BA")):
        s = sig[sig.metric == metric]
        put(f"NSIG_{tag}", str(int((s.p_bh < 0.05).sum())))
        put(f"NTESTS_{tag}", str(len(s)))
    # Sensitivity: the same declared family resampled over families.
    sig_fam = con[(con.unit == "family") & (con.threshold_rule == "fixed") & con.p_bh.notna()]
    for metric, tag in (("macro_f1", "F1"), ("roc_auc", "AUC")):
        s = sig_fam[sig_fam.metric == metric]
        assert len(s) == len(sig[sig.metric == metric])
        put(f"NSIG_{tag}_FAM", str(int((s.p_bh < 0.05).sum())))
        put(f"NSIG_{tag}_FAM_NEG", str(int(((s.p_bh < 0.05)
                                             & (s.diff_p1_minus_comparator < 0)).sum())))
        wg = sig[sig.metric == metric].set_index(["comparator", "model"])
        wf = s.set_index(["comparator", "model"])
        ratio = ((wf.diff_hi - wf.diff_lo) / (wg.diff_hi - wg.diff_lo)).dropna()
        assert len(ratio) == len(s)
        put(f"FAMW_RATIO_{tag}", f"{ratio.median():.2f}")
        # Contrasts that are significant under one resampling unit only.
        in_group = set(wg.index[wg.p_bh < 0.05])
        in_family = set(wf.index[wf.p_bh < 0.05])
        label = (lambda pm: f"{MODEL[pm[1]]} under {names[pm[0]]}")
        put(f"SIG_{tag}_FAMILY_ONLY", join_names(
            [label(pm) for pm in sorted(in_family - in_group, key=lambda q: (ORDER.index(q[0]), q[1]))]))
        put(f"SIG_{tag}_GROUP_ONLY", join_names(
            [label(pm) for pm in sorted(in_group - in_family, key=lambda q: (ORDER.index(q[0]), q[1]))]))
        put(f"NSIG_{tag}_BOTH_UNITS", str(len(in_group & in_family)))
    # Pooled ROC-AUC of the four models under family holdout.
    pooled_p3 = [level("P3", m, "roc_auc")[0] for m in TAB_MODELS]
    put("AUC_P3_MIN", f3(min(pooled_p3)))
    put("AUC_P3_MAX", f3(max(pooled_p3)))

    # Detail table: full levels with intervals, both threshold rules and units.
    sup = []
    for rule in ("fixed", "validation"):
        for p in ORDER + SENS:
            for m in TAB_MODELS:
                v, lo, hi = level(p, m, "macro_f1", rule)
                b, blo, bhi = level(p, m, "balanced_accuracy", rule)
                a, alo, ahi = level(p, m, "roc_auc", rule)
                r, _, _ = level(p, m, "recall_free", rule)
                sup.append(" & ".join([rule if (p == "P1" and m == "logreg") else "",
                                       COMP[p] if m == "logreg" else "", MODEL[m],
                                       f"{f3(v)} [{f3(lo)}, {f3(hi)}]",
                                       f"{f3(b)} [{f3(blo)}, {f3(bhi)}]",
                                       f"{f3(a)} [{f3(alo)}, {f3(ahi)}]", pct(r)]) + r" \\")
            if p == ORDER[-1] or p == SENS[-1]:
                sup.append(r"\midrule")
    write_table("detail_pooled_levels", sup[:-1])
    fam = []
    for p in ORDER[1:]:
        for m in TAB_MODELS:
            c1 = contrast(p, m, "macro_f1")
            c2 = contrast(p, m, "macro_f1", unit="family")
            a1 = contrast(p, m, "roc_auc")
            a2 = contrast(p, m, "roc_auc", unit="family")
            fam.append(" & ".join([COMP[p] if m == "logreg" else "", MODEL[m],
                                   ci_pp(c1.diff_p1_minus_comparator, c1.diff_lo, c1.diff_hi),
                                   pv(c1.p_bh),
                                   f"[{sgn(100 * c2.diff_lo)}, {sgn(100 * c2.diff_hi)}]",
                                   pv(c2.p_bh),
                                   ci_pp(a1.diff_p1_minus_comparator, a1.diff_lo, a1.diff_hi),
                                   pv(a1.p_bh),
                                   f"[{sgn(100 * a2.diff_lo)}, {sgn(100 * a2.diff_hi)}]",
                                   pv(a2.p_bh)]) + r" \\")
    write_table("detail_contrasts", fam)


# ------------------------------------------------------------- mechanism ----
def mechanism_numbers(put, write_table, cfg):
    det = pd.read_csv(RES / "cv_summary/free_row_detection.csv")
    for p in ["P1", "PX", "P2", "P4_0p999", "P3"]:
        for m in TAB_MODELS:
            g = det[(det.protocol == p) & (det.model == m)]
            tw = g[g.identical_free_twin]
            nt = g[~g.identical_free_twin]
            put(f"DET_TWIN_{key(p)}_{key(m)}", pct(tw.detection_rate.mean()) if len(tw) else "--")
            put(f"DET_NOTWIN_{key(p)}_{key(m)}", pct(nt.detection_rate.mean()) if len(nt) else "--")
    put("N_FREE_WITH_TWIN", str(int(det[(det.protocol == "P1") & (det.model == "rf")]
                                    .identical_free_twin.sum())))
    wf = pd.read_csv(RES / "cv_summary/within_family_auc.csv")
    for _, r in wf.iterrows():
        put(f"WFAUC_{key(r.protocol)}_{key(r.model)}_{key(r.population)}", f3(r.within_family_auc))
        put(f"PAUC_{key(r.protocol)}_{key(r.model)}_{key(r.population)}", f3(r.pooled_auc))
    put("WF_NFAM_P3", str(int(wf[wf.protocol == "P3"].families_with_both_classes.iloc[0])))
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv").set_index("sample_id")
    lowest = []
    for rep in cfg["cv"]["repetitions"]:
        pr = pd.read_parquet(RES / f"cv/predictions/P3_rep{rep}.parquet")
        pr = pr[(pr.model == "logreg") & (pr.part == "test")].sort_values("y_prob")
        first = pr.iloc[0]
        lowest.append((int(first.y_true), man.loc[int(first.sample_id), "family"]))
    assert all(y == 0 for y, _ in lowest) and len({f for _, f in lowest}) == 1, lowest
    put("LR_P3_LOWEST_FAMILY", lowest[0][1].upper())


# ------------------------------------------------------- released pipeline ----
def published_tables(put, write_table, cfg):
    res = pd.read_csv(RES / "published/kalais_case_study.csv")
    allr = res[res.subset == "all"]
    rel = allr[allr.design == "as_released"]
    pub = rel[rel.split_seed == 1].set_index("model")
    first = pub.iloc[0]
    put("KAL_ROWS_DUP", f"{int(first.n_rows_after_duplication):,}".replace(",", "{,}"))
    put("KAL_FREE_DUP", f"{int(first.n_free_after_duplication):,}".replace(",", "{,}"))
    put("KAL_FEATURES", str(int(first.n_features_after_filter)))
    put("KAL_TEST", str(int(first.n_test)))
    put("KAL_TEST_TWIN", str(int(first.test_rows_with_identical_training_row)))
    put("KAL_TEST_TWIN_PCT", pct(first.test_rows_with_identical_training_row / first.n_test))
    put("KAL_FREE_DUP_PCT", pct(first.n_free_after_duplication / first.n_rows_after_duplication))
    copies = int(first.n_rows_after_duplication - first.n_rows_before_duplication)
    assert copies > 0
    put("KAL_COPIES", cnt(copies))
    put("KAL_ROWS_COMPLETE", str(int(first.n_rows_before_duplication)))
    order = ["gb", "rf", "knn", "xgb", "mlp", "svm", "lr"]
    # Printed precision of the reported accuracies (Kalais 2020, Table 4).
    printed = {"gb": 2, "rf": 0, "knn": 2, "svm": 1, "lr": 2, "xgb": 2, "mlp": 2}
    # Group-bootstrap intervals of the corrected re-evaluation.
    civ = pd.read_csv(RES / "published/corrected_intervals.csv")
    civ = civ[civ.unit == "p4_group_0.999"].set_index(["design", "model"])
    lines = []
    for m in order:
        r = pub.loc[m]
        cells = [MODEL[m], f"{r.published_accuracy_pct:.{printed[m]}f}",
                 f"{100 * r.accuracy:.2f}", f3(r.macro_f1)]
        for d in ("corrected_P1", "corrected_P4", "corrected_P3"):
            g = allr[(allr.design == d) & (allr.model == m)]
            assert abs(g.macro_f1.mean() - civ.loc[(d, m), "macro_f1"]) < 1e-12
            cells.append(f3(g.macro_f1.mean())
                         + (r"$^{\dagger}$" if civ.loc[(d, m), "interval_above_floor"] else ""))
        g = allr[(allr.design == "corrected_P1") & (allr.model == m)]
        cells.append(f1(100 * g.accuracy.mean()))
        lines.append(" & ".join(cells) + r" \\")
        put(f"KAL_PUB_{key(m)}", f"{r.published_accuracy_pct:.{printed[m]}f}")
        put(f"KAL_REP_{key(m)}", f"{100 * r.accuracy:.2f}")
        put(f"KAL_F1REL_{key(m)}", f3(r.macro_f1))
        for d in ("corrected_P1", "corrected_P4", "corrected_P3"):
            g = allr[(allr.design == d) & (allr.model == m)]
            put(f"KAL_F1_{key(d)}_{key(m)}", f3(g.macro_f1.mean()))
            put(f"KAL_ACC_{key(d)}_{key(m)}", f1(100 * g.accuracy.mean()))
            put(f"KAL_REC_{key(d)}_{key(m)}", pct(g.recall_free.mean()))
        rr = rel[rel.model == m]
        put(f"KAL_REP_MIN_{key(m)}", f1(100 * rr.accuracy.min()))
        put(f"KAL_REP_MAX_{key(m)}", f1(100 * rr.accuracy.max()))
    write_table("published", lines)
    sub = res[(res.design == "as_released") & (res.split_seed == 1)]
    tw = sub[sub.subset == "with_identical_training_row"].set_index("model")
    nt = sub[sub.subset == "without_identical_training_row"].set_index("model")
    for m in order:
        put(f"KAL_ACC_TWIN_{key(m)}", f1(100 * tw.loc[m, "accuracy"]))
        put(f"KAL_ACC_NOTWIN_{key(m)}", f1(100 * nt.loc[m, "accuracy"]))
        put(f"KAL_REC_NOTWIN_{key(m)}", pct(nt.loc[m, "recall_free"]))
    lines = []
    for m in order:
        rr = rel[rel.model == m]
        cells = [MODEL[m], f1(100 * tw.loc[m, "accuracy"]), f1(100 * nt.loc[m, "accuracy"]),
                 f"{f1(100 * rr.accuracy.min())}--{f1(100 * rr.accuracy.max())}"]
        for d in ("corrected_P1", "corrected_P4", "corrected_P3"):
            g = allr[(allr.design == d) & (allr.model == m)]
            cells.append(pct(g.recall_free.mean()))
        lines.append(" & ".join(cells) + r" \\")
    write_table("detail_published", lines)
    put("KAL_SPLIT_SEEDS", str(int(rel.split_seed.nunique())))
    put("KAL_NOTWIN_ROWS", str(int(nt.iloc[0].subset_rows)))
    put("KAL_NOTWIN_FREE", str(int(nt.iloc[0].subset_free_rows)))
    put("KAL_TWIN_FREE", str(int(tw.iloc[0].subset_free_rows)))
    from src.eval.floors import all_infected_floor as _fl
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    heldfam = json.load(open(ROOT / "data/manifests/hero_p3_families.json"))["held_out_families"]
    floor = {"CP1": _fl(man.label)["macro_f1"], "CP4": _fl(man.label)["macro_f1"],
             "CP3": _fl(man[man.family.isin(heldfam)].label)["macro_f1"]}
    prose = {"gb": "gradient boosting", "rf": "RF", "knn": "the $k$-nearest-neighbour classifier",
             "xgb": "XGBoost", "mlp": "the MLP", "svm": "the support vector machine", "lr": "LR"}
    for d, tag in (("corrected_P1", "CP1"), ("corrected_P4", "CP4"), ("corrected_P3", "CP3")):
        means = allr[allr.design == d].groupby("model").macro_f1.mean()
        put(f"KAL_F1_{tag}_MIN", f3(means.min()))
        put(f"KAL_F1_{tag}_MAX", f3(means.max()))
        above = [m for m in order if means[m] > floor[tag]]
        put(f"KAL_{tag}_ABOVE_N", str(len(above)))
        names = [prose[m] for m in above]
        put(f"KAL_{tag}_ABOVE_LIST", join_names(names))
        # Classifiers whose interval, and not only the estimate, is above the floor.
        shown = [m for m in order if civ.loc[(d, m), "interval_above_floor"]]
        # The corrected designs score the complete rows; their floor agrees with
        # the floor of the full population to the printed precision.
        assert all(f3(civ.loc[(d, m), "floor_macro_f1"]) == f3(floor[tag]) for m in order)
        put(f"KAL_{tag}_CIABOVE_N", str(len(shown)))
        put(f"KAL_{tag}_CIABOVE_LIST", join_names([prose[m] for m in shown]))
        for m in order:
            c = civ.loc[(d, m)]
            put(f"KAL_F1CI_{tag}_{key(m)}", f"[{f3(c.macro_f1_lo)}, {f3(c.macro_f1_hi)}]")
    put("KAL_CORR_ROWS", str(int(civ.loc[("corrected_P1", "knn"), "n_rows"])))
    put("KAL_CORR_ROWS_P3", str(int(civ.loc[("corrected_P3", "knn"), "n_rows"])))
    facts = json.load(open(RES / "published/duplication_facts.json"))
    assert facts["appended_copies"] == copies == facts["copies_of_trojan_free_rows"]
    assert facts["test_rows_identical_in_retained_features"] == int(
        first.test_rows_with_identical_training_row)
    put("KAL_COPIED_ROWS", str(facts["distinct_rows_copied"]))
    put("KAL_TEST_TWIN_ALLFEAT", str(facts["test_rows_identical_in_all_features"]))
    put("KAL_FEATURES_RELEASED", str(facts["features_released"]))
    assert facts["trojan_free_test_rows_identical_in_all_features"] == facts["trojan_free_test_rows"]
    acc = allr[allr.design == "corrected_P1"].groupby("model").accuracy.mean()
    low = [m for m in order if acc[m] < 0.5]
    put("KAL_CP1_LOWACC_N", str(len(low)))
    put("KAL_CP1_LOWACC_LIST", join_names([prose[m] for m in low]))
    # Printed precision of the reported accuracies (Kalais 2020, Table 4).
    decimals = {"gb": 2, "rf": 0, "knn": 2, "svm": 1, "lr": 2, "xgb": 2, "mlp": 2}
    exact = sorted(m for m in order if round(100 * pub.loc[m, "accuracy"], decimals[m])
                   == round(pub.loc[m, "published_accuracy_pct"], decimals[m]))
    assert exact == sorted(["gb", "rf", "knn", "svm", "lr"]), exact
    rows_off = abs(pub.loc["xgb", "published_accuracy_pct"] / 100 - pub.loc["xgb", "accuracy"]) \
        * pub.loc["xgb", "n_test"]
    assert round(rows_off) == 1, rows_off
    put("KAL_N_EXACT", str(len(exact)))
    # Re-implemented MLP on the released split over several initialization seeds.
    spread = pd.read_csv(RES / "published/mlp_seed_spread.csv")
    acc = 100 * spread.accuracy
    reported = float(pub.loc["mlp", "published_accuracy_pct"])
    put("KAL_MLP_SEEDS", str(len(spread)))
    put("KAL_MLP_MIN", f"{acc.min():.2f}")
    put("KAL_MLP_MAX", f"{acc.max():.2f}")
    put("KAL_MLP_MEDIAN", f"{acc.median():.2f}")
    put("KAL_MLP_N_ABOVE_REPORTED", str(int((acc > reported).sum())))
    tabulated = spread[spread.seed == 1].accuracy.iloc[0]
    assert abs(tabulated - pub.loc["mlp", "accuracy"]) < 1e-12
    dev = json.load(open(RES / "published/deviations.json"))
    put("KAL_N_DEVIATIONS", str(len(dev["deviations"])))


# ------------------------------------------------------------- removal ----
def removal_tables(put, write_table, cfg):
    s = RES / "extension_summary"
    agg = pd.read_csv(s / "dedup_aggregated.csv")
    ec = pd.read_csv(s / "dedup_target_vs_control.csv")
    ef = pd.read_csv(s / "dedup_target_vs_family_control.csv")
    comp = pd.read_csv(s / "dedup_composition.csv")
    runs = pd.read_csv(s / "extension_per_run.csv")
    tgt = runs[(runs.study == "deduplication") & (runs.arm == "targeted") & (runs.model == "logreg")]
    full = tgt[tgt.fraction == 1.0]
    zero = tgt[tgt.fraction == 0.0]
    put("RM_TRAIN_ORIG", str(int(zero.n_train.iloc[0])))
    assert zero.n_train.nunique() == 1
    candidates = (zero.set_index("seed").n_train - full.set_index("seed").n_train)
    assert candidates.notna().all() and len(candidates) == len(cfg["deduplication"]["seeds"])
    put("RM_CAND_MIN", str(int(candidates.min())))
    put("RM_CAND_MAX", str(int(candidates.max())))
    # Trojan-free rows in the frozen partitions (stratified splits).
    labels = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv").set_index(
        "sample_id").label
    free_test, free_train = set(), set()
    for seed in cfg["deduplication"]["seeds"]:
        split = json.load(open(
            ROOT / f"data/manifests/split_hero_dedup_target_f0p00_seed{seed}.json"))
        assert split["n_removed"] == 0
        free_test.add(int((labels.loc[split["test_idx"]] == 0).sum()))
        free_train.add(int((labels.loc[split["train_idx"]] == 0).sum()))
    assert len(free_test) == 1 and len(free_train) == 1
    put("RM_TEST_FREE", str(free_test.pop()))
    put("RM_TRAIN_FREE", str(free_train.pop()))
    put("RM_LEFT_MIN", str(int(full.n_train.min())))
    put("RM_LEFT_MAX", str(int(full.n_train.max())))
    put("RM_LEFT_MEAN", f"{full.n_train.mean():.0f}")
    c = comp[(comp.fraction == 1.0)]
    cc = c[c.arm == "control"]
    fc = c[c.arm == "family_control"]
    put("RM_CTRL_PAIRS", cnt(cc.remaining_near_pairs_train_test.mean()))
    put("RM_CTRL_ROWS", f"{cc.test_rows_with_near_neighbor_remaining.mean():.0f}")
    put("RM_FAM_PAIRS", cnt(fc.remaining_near_pairs_train_test.mean()))
    put("RM_FAM_ROWS", f"{fc.test_rows_with_near_neighbor_remaining.mean():.0f}")
    put("RM_CTRL_TV", f"{cc.family_tv_distance_to_targeted.mean():.2f}")
    put("RM_FAM_JACCARD", f"{fc.jaccard_with_targeted_removal.mean():.2f}")
    for frac in (0.25, 0.5, 0.75, 1.0):
        c = comp[(comp.fraction == frac)]
        for arm, tag in (("targeted", "TGT"), ("control", "CTRL"), ("family_control", "FAM")):
            put(f"RM_EXPO_{tag}_{int(frac * 100)}",
                f1(c[c.arm == arm].test_rows_with_near_neighbor_remaining.mean()))
        put(f"RM_FAM_JACCARD_{int(frac * 100)}",
            f"{c[c.arm == 'family_control'].jaccard_with_targeted_removal.mean():.2f}")
    put("RM_TEST_ROWS", str(int(tgt.n_test.iloc[0])))
    assert tgt.n_test.nunique() == 1
    for frac in (0.5, 1.0):
        c = comp[(comp.fraction == frac)]
        put(f"RM_FAM_PAIRS_{int(frac * 100)}", cnt(c[c.arm == 'family_control'].remaining_near_pairs_train_test.mean()))
        put(f"RM_CTRL_TV_{int(frac * 100)}", f"{c[c.arm == 'control'].family_tv_distance_to_targeted.mean():.2f}")
    # Article table: one row per removal fraction with the overlap of the
    # removed rows, the exposure of each arm, and both contrasts per model.
    lines = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        c = comp[comp.fraction == frac]
        exposure = "/".join(
            f"{c[c.arm == arm].test_rows_with_near_neighbor_remaining.mean():.0f}"
            for arm in ("targeted", "control", "family_control"))
        overlap = f"{c[c.arm == 'family_control'].jaccard_with_targeted_removal.mean():.2f}"
        cells = [f"{int(frac * 100)}", overlap, exposure]
        for eff, half_width in ((ec, False), (ef, True)):
            for m in TAB_MODELS:
                e = eff[(eff.model == m) & (eff.fraction == frac) & (eff.metric == "macro_f1")].iloc[0]
                cell = sgn(e.difference_pp)
                if half_width:
                    cell += f" $\\pm$ {f1(e.ci95_pp)}"
                cells.append(cell + (r"$^{\ast}$" if e.p_bh < 0.05 else ""))
        lines.append(" & ".join(cells) + r" \\")
    write_table("removal", lines)
    # Detail table: every contrast with its adjusted p-value and resolution.
    lines = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        for k, m in enumerate(TAB_MODELS):
            t = agg[(agg.model == m) & (agg.arm == "targeted") & (agg.fraction == frac)].iloc[0]
            cells = [f"{int(frac * 100)}" if k == 0 else "", MODEL[m], f3(t.macro_f1_mean)]
            for eff in (ec, ef):
                e = eff[(eff.model == m) & (eff.fraction == frac) & (eff.metric == "macro_f1")].iloc[0]
                cells += [f"{sgn(e.difference_pp)} $\\pm$ {f1(e.ci95_pp)}", pv(e.p_bh),
                          f1(e.mde80_pp)]
            lines.append(" & ".join(cells) + r" \\")
        if frac != 1.0:
            lines.append(r"\midrule")
    write_table("detail_removal_resolution", lines)
    pairs = pd.concat([ec, ef]).n_pairs
    assert pairs.nunique() == 1 and int(pairs.iloc[0]) == len(cfg["deduplication"]["seeds"])
    put("RM_NSEEDS", str(int(pairs.iloc[0])))
    fam_f1 = ef[ef.metric == "macro_f1"]
    put("RMF_MDE_MIN", f1(fam_f1.mde80_pp.min()))
    put("RMF_MDE_MAX", f1(fam_f1.mde80_pp.max()))
    put("RMF_CI_MIN", f1(fam_f1.ci95_pp.min()))
    put("RMF_CI_MAX", f1(fam_f1.ci95_pp.max()))
    high = fam_f1[fam_f1.fraction >= 0.75]
    put("RMF_MDE_HIGH_MIN", f1(high.mde80_pp.min()))
    put("RMF_MDE_HIGH_MAX", f1(high.mde80_pp.max()))
    put("RMF_MIN_DIFF", sgn(fam_f1.difference_pp.min()))
    put("RMF_MAX_DIFF", sgn(fam_f1.difference_pp.max()))
    put("RMF_N_NEGATIVE", str(int((fam_f1.difference_pp < 0).sum())))
    for m in TAB_MODELS:
        for frac in (0.25, 0.5, 0.75, 1.0):
            e = fam_f1[(fam_f1.model == m) & (fam_f1.fraction == frac)].iloc[0]
            put(f"RMF_{int(frac * 100)}_{key(m)}_MDE", f1(e.mde80_pp))
    cls_f1 = ec[ec.metric == "macro_f1"]
    sig = cls_f1[cls_f1.p_bh < 0.05].sort_values(["fraction", "model"])
    put("RMC_SIG_LIST", join_names([f"{MODEL[r.model]} at {int(r.fraction * 100)}\\%"
                                    for r in sig.itertuples()]))
    sigf = fam_f1[fam_f1.p_bh < 0.05].sort_values(["fraction", "model"])
    put("RMF_SIG_LIST", join_names([f"{MODEL[r.model]} at {int(r.fraction * 100)}\\%"
                                    for r in sigf.itertuples()]))
    raw_sig = fam_f1[fam_f1.p_raw < 0.05].sort_values(["fraction", "model"])
    put("RMF_NSIG_RAW", str(len(raw_sig)))
    put("RMF_RAW_SIG_LIST", join_names([f"{MODEL[r.model]} at {int(r.fraction * 100)}\\%"
                                        for r in raw_sig.itertuples()]))
    # Statements made in the text about the two contrasts.
    assert (fam_f1.difference_pp < 0).all(), "a family-matched difference is not negative"
    assert {(r.model, r.fraction) for r in sigf.itertuples()} == {
        ("logreg", 0.75), ("logreg", 1.0), ("rf", 0.75), ("rf", 1.0)}, sigf
    largest = cls_f1.loc[cls_f1.groupby("model").difference_pp.idxmin()].set_index("model")
    assert dict(largest.fraction) == {"logreg": 0.75, "mlp": 0.75, "rf": 1.0, "xgb": 1.0}
    joined = sigf.merge(cls_f1, on=["model", "fraction"], suffixes=("_fam", "_cls"))
    share = joined.difference_pp_fam / joined.difference_pp_cls
    put("RMF_SHARE_MIN", pct(share.min()))
    put("RMF_SHARE_MAX", pct(share.max()))
    other = fam_f1[fam_f1.model.isin(["xgb", "mlp"]) & (fam_f1.fraction >= 0.75)]
    put("RMF_MDE_XM_MIN", f1(other.mde80_pp.min()))
    put("RMF_MDE_XM_MAX", f1(other.mde80_pp.max()))
    for m in TAB_MODELS:
        for frac in (0.25, 0.5, 0.75, 1.0):
            for eff, tag in ((ec, "C"), (ef, "F")):
                e = eff[(eff.model == m) & (eff.fraction == frac) & (eff.metric == "macro_f1")].iloc[0]
                k = f"RM{tag}_{int(frac * 100)}_{key(m)}"
                put(k, sgn(e.difference_pp))
                put(k + "_ABS", f1(abs(e.difference_pp)))
                put(k + "_CI", f1(e.ci95_pp))
                put(k + "_P", pv(e.p_bh))
            for arm in ("targeted", "control", "family_control"):
                a = agg[(agg.model == m) & (agg.arm == arm) & (agg.fraction == frac)].iloc[0]
                put(f"RMLEVEL_{key(arm)}_{int(frac * 100)}_{key(m)}", f3(a.macro_f1_mean))
        base = agg[(agg.model == m) & (agg.arm == "targeted") & (agg.fraction == 0)].iloc[0]
        put(f"RMBASE_{key(m)}", f3(base.macro_f1_mean))
    for tag, eff in (("C", ec), ("F", ef)):
        e = eff[eff.metric == "macro_f1"]
        put(f"RM{tag}_NSIG", str(int((e.p_bh < 0.05).sum())))
        put(f"RM{tag}_NTESTS", str(len(e)))
        put(f"RM{tag}_MAXABS", f1(e.difference_pp.abs().max()))
        put(f"RM{tag}_MINP", pv(e.p_bh.min()))
    from src.viz.paper_figures import removal_floor
    put("RM_FLOOR", f3(removal_floor()))
    # The text states that every model lies below the floor after full
    # targeted removal.
    full_targeted = agg[(agg.arm == "targeted") & (agg.fraction == 1.0)]
    assert (full_targeted.macro_f1_mean < removal_floor()).all()
    t50 = comp[(comp.fraction == 0.5) & (comp.arm == "targeted")]
    put("RM_TGT_PAIRS_50", cnt(t50.remaining_near_pairs_train_test.mean()))


# ----------------------------------------------------------- independent ----
def independent_tables(put, write_table, cfg):
    pts = pd.read_csv(RES / "independent/pooled_metrics.csv")
    con = pd.read_csv(RES / "independent/contrasts_vs_p1.csv")
    cont = pd.read_csv(RES / "independent/contamination_summary.csv").set_index("protocol")
    fx = pts[pts.threshold_rule == "fixed"]
    cr = pd.read_csv(RES / "independent/class_recall.csv").set_index(["protocol", "model"])
    lines = []
    for p in ["P1", "PX", "P4_0p999", "P3"]:
        cells = [COMP[p] if p != "P3" else "P3 module-family holdout",
                 pct(cont.loc[p, "share_ge_0.999"])]
        for m in TAB_MODELS:
            r = fx[(fx.protocol == p) & (fx.model == m)].iloc[0]
            cells.append(f3(r.macro_f1))
        for m in TAB_MODELS:
            r = fx[(fx.protocol == p) & (fx.model == m)].iloc[0]
            cells.append(f3(r.roc_auc))
        for m in TAB_MODELS:
            r = fx[(fx.protocol == p) & (fx.model == m)].iloc[0]
            assert abs(r.recall_free - cr.loc[(p, m), "recall_free"]) < 1e-12
            cells.append(f"{pct(cr.loc[(p, m), 'recall_free'])}/"
                         f"{pct(cr.loc[(p, m), 'recall_infected'])}")
            put(f"IND_RECI_{key(p)}_{key(m)}", pct(cr.loc[(p, m), "recall_infected"]))
        lines.append(" & ".join(cells) + r" \\")
        for m in TAB_MODELS:
            r = fx[(fx.protocol == p) & (fx.model == m)].iloc[0]
            put(f"IND_F1_{key(p)}_{key(m)}", f3(r.macro_f1))
            put(f"IND_F1CI_{key(p)}_{key(m)}", f"[{f3(r.macro_f1_lo)}, {f3(r.macro_f1_hi)}]")
            put(f"IND_AUC_{key(p)}_{key(m)}", f3(r.roc_auc))
            put(f"IND_REC_{key(p)}_{key(m)}", pct(r.recall_free))
            if p != "P1":
                c = con[(con.comparator == p) & (con.model == m) & (con.metric == "macro_f1")
                        & (con.threshold_rule == "fixed")].iloc[0]
                put(f"IND_DF1_{key(p)}_{key(m)}", sgn(100 * c.diff_p1_minus_comparator))
                put(f"IND_DF1CI_{key(p)}_{key(m)}", f"[{sgn(100 * c.diff_lo)}, {sgn(100 * c.diff_hi)}]")
                put(f"IND_DF1P_{key(p)}_{key(m)}", pv(c.p_bh))
    write_table("independent", lines)
    s = con[(con.threshold_rule == "fixed") & (con.metric == "macro_f1")]
    put("IND_NSIG_F1", str(int((s.p_bh < 0.05).sum())))
    px = s[s.comparator == "PX"].diff_p1_minus_comparator
    put("IND_DF1_PX_MIN", sgn(100 * px.min()))
    put("IND_DF1_PX_MAX", sgn(100 * px.max()))
    p4 = s[(s.comparator == "P4_0p999") & s.model.isin(["logreg", "xgb", "mlp"])]
    put("IND_DF1_P4_MIN3", sgn(100 * p4.diff_p1_minus_comparator.min()))
    put("IND_DF1_P4_MAX3", sgn(100 * p4.diff_p1_minus_comparator.max()))
    put("IND_P4_MAXP3", pv(p4.p_bh.max()))
    rec = {(r.protocol, r.model): r.recall_free for r in fx.itertuples()}
    put("IND_REC_P3_GT_P1_N", str(sum(rec[("P3", m)] > rec[("P1", m)] for m in TAB_MODELS)))
    put("IND_REC_P3_GT_P4_N", str(sum(rec[("P3", m)] > rec[("P4_0p999", m)] for m in TAB_MODELS)))
    put("IND_NTESTS", str(len(s)))
    put("IND_PX_NSIG", str(int((s[s.comparator == "PX"].p_bh < 0.05).sum())))
    put("IND_PX_SIG_MAXP", pv(s[(s.comparator == "PX") & (s.p_bh < 0.05)].p_bh.max()))
    put("IND_PX_SIG_LIST", " and ".join(MODEL[m] for m in TAB_MODELS
                                        if s[(s.comparator == "PX") & (s.model == m)].p_bh.iloc[0] < 0.05))
    rf3 = s[(s.comparator == "P3") & (s.model == "rf")].iloc[0]
    put("IND_GAIN_P3_RF", sgn(-100 * rf3.diff_p1_minus_comparator))
    # Every interval against the floor of the release, both threshold rules.
    floor = json.load(open(RES / "independent/census.json"))["floor"]["macro_f1"]
    for rule in ("fixed", "validation"):
        t = pts[pts.threshold_rule == rule]
        put(f"IND_ABOVE_FLOOR_{rule.upper()}", str(int((t.macro_f1_lo > floor).sum())))
        put(f"IND_LEVELS_{rule.upper()}", str(len(t)))
    held_out = fx[fx.protocol == "P3"]
    put("IND_F1_P3_MIN", f3(held_out.macro_f1.min()))
    put("IND_F1_P3_MAX", f3(held_out.macro_f1.max()))
    put("IND_F1LO_P3_MIN", f3(held_out.macro_f1_lo.min()))
    put("IND_AUC_P3_MIN", f3(held_out.roc_auc.min()))
    put("IND_AUC_P3_MAX", f3(held_out.roc_auc.max()))
    # Dependence of the family-holdout contrast on threshold rule and metric.
    val = con[(con.threshold_rule == "validation") & (con.metric == "macro_f1")]
    put("IND_VAL_NTESTS", str(len(val)))
    put("IND_VAL_NDECREASE", str(int((val.diff_p1_minus_comparator > 0).sum())))
    for m in TAB_MODELS:
        v = val[(val.comparator == "P3") & (val.model == m)].iloc[0]
        put(f"IND_F1VAL_P1_{key(m)}", f3(v.p1))
        put(f"IND_F1VAL_P3_{key(m)}", f3(v.comparator_value))
        put(f"IND_DF1VALP_P3_{key(m)}", pv(v.p_bh))
        a = con[(con.threshold_rule == "fixed") & (con.metric == "roc_auc")
                & (con.comparator == "P3") & (con.model == m)].iloc[0]
        put(f"IND_DAUCP_P3_{key(m)}", pv(a.p_bh))
        for comp_name, tag in (("P4_0p999", "P4"), ("P3", "P3")):
            r = con[(con.threshold_rule == "fixed") & (con.metric == "recall_free")
                    & (con.comparator == comp_name) & (con.model == m)].iloc[0]
            put(f"IND_DRECF_{tag}_{key(m)}", sgn(-100 * r.diff_p1_minus_comparator))
            put(f"IND_DRECFCI_{tag}_{key(m)}",
                f"[{sgn(-100 * r.diff_hi)}, {sgn(-100 * r.diff_lo)}]")
    rise = con[(con.threshold_rule == "fixed") & (con.metric == "recall_free")]
    for comp_name, tag in (("P4_0p999", "P4"), ("P3", "P3")):
        h = rise[rise.comparator == comp_name]
        put(f"IND_DRECF_{tag}_MIN", sgn(-100 * h.diff_p1_minus_comparator.max()))
        put(f"IND_DRECF_{tag}_MAX", sgn(-100 * h.diff_p1_minus_comparator.min()))
        excl = h[(h.diff_lo > 0) | (h.diff_hi < 0)]
        put(f"IND_DRECF_{tag}_NEXCL", str(len(excl)))
        put(f"IND_DRECF_{tag}_EXCL_LIST", join_names(
            [MODEL[m] if m != "mlp" else "the MLP" for m in TAB_MODELS if m in set(excl.model)]))
    a4 = con[(con.threshold_rule == "fixed") & (con.metric == "roc_auc") & (con.comparator == "P4_0p999")]
    put("IND_DAUC_P4_MIN", sgn(100 * a4.diff_p1_minus_comparator.min()))
    put("IND_DAUC_P4_MAX", sgn(100 * a4.diff_p1_minus_comparator.max()))
    put("IND_DAUC_P4_MAXP", pv(a4.p_bh.max()))

    # Class-wise recall and same-family modules in the training pool.
    free = cr.recall_free.unstack("model")
    inf = cr.recall_infected.unstack("model")
    for p, tag in (("P1", "P1"), ("P4_0p999", "P4"), ("P3", "P3")):
        put(f"IND_RECF_{tag}_MIN", pct(free.loc[p].min()))
        put(f"IND_RECF_{tag}_MAX", pct(free.loc[p].max()))
    put("IND_RECF_P4_MAXCHANGE", f1(100 * (free.loc["P4_0p999"] - free.loc["P1"]).abs().max()))
    put("IND_RECI_P4_LT_P1_N", str(int((inf.loc["P4_0p999"] < inf.loc["P1"]).sum())))
    put("IND_RECI_P3_LT_P1_N", str(int((inf.loc["P3"] < inf.loc["P1"]).sum())))
    se = pd.read_csv(RES / "independent/sibling_exposure.csv").set_index(["protocol", "label"])
    put("IND_SIB_INF_P1", f1(se.loc[("P1", 1), "pool_same_family_infected"]))
    put("IND_SIB_INF_NEAR_P1", f1(se.loc[("P1", 1), "pool_same_family_infected_near"]))
    put("IND_SIB_INF_NEAR_P4", f1(se.loc[("P4_0p999", 1), "pool_same_family_infected_near"]))
    put("IND_SIB_INF_SAMELABEL_P1",
        pct(1 - se.loc[("P1", 1), "nearest_pool_module_opposite_label"]))
    put("IND_SIB_FREE_P1", f1(se.loc[("P1", 0), "pool_same_family_infected"]))
    put("IND_SIB_FREE_P4", f1(se.loc[("P4_0p999", 0), "pool_same_family_infected"]))
    put("IND_SIB_FREE_OPP_P1", pct(se.loc[("P1", 0), "nearest_pool_module_opposite_label"]))
    put("IND_SIB_FREE_NEAR_MAX",
        f1(se.xs(0, level="label").pool_same_family_infected_near.max()))
    ex = json.load(open(RES / "independent/sibling_example.json"))
    put("IND_EX_MODULE", ex["module"].replace("_", r"\_"))
    put("IND_EX_VARIANTS", str(ex["infected_siblings"]))
    put("IND_EX_SIM_MIN", f"{ex['min_similarity_to_infected_sibling']:.2f}")
    put("IND_EX_SIM_MAX", f"{ex['max_similarity_to_infected_sibling']:.2f}")
    for p, tag in (("P1", "P1"), ("PX", "PX"), ("P4_0p999", "P4"), ("P3", "P3")):
        b = ex["by_comparator"][p]
        put(f"IND_EX_POOL_{tag}", f1(b["mean_infected_siblings_in_pool"]))
        for m in TAB_MODELS:
            v = b["models"][m]
            put(f"IND_EX_FREEOK_{tag}_{key(m)}", str(v["module_predicted_trojan_free"]))
            put(f"IND_EX_VAROK_{tag}_{key(m)}", str(v["variants_predicted_infected"]))
            put(f"IND_EX_VARN_{tag}_{key(m)}", str(v["variant_predictions"]))
            put(f"IND_EX_REPS_{tag}_{key(m)}", str(v["repetitions"]))
    # The text states one count for LR and the MLP under family holdout.
    held = ex["by_comparator"]["P3"]["models"]
    assert (held["logreg"]["variants_predicted_infected"]
            == held["mlp"]["variants_predicted_infected"])


# ---------------------------------------------------------------- graphs ----
def graph_tables(put, write_table, cfg):
    g = pd.read_csv(RES / "graph_cv_summary/pooled_metrics.csv")
    lines = []
    for ds, label in (("pt1721_ast", "AST"), ("pt1721_dfg", "DFG")):
        for m in ["gcn", "gat", "meanpool_mlp"]:
            a = g[(g.dataset == ds) & (g.model == m) & (g.protocol == "P1") & (g.population == "all23")].iloc[0]
            b = g[(g.dataset == ds) & (g.model == m) & (g.protocol == "P1") & (g.population == "fam16")].iloc[0]
            c = g[(g.dataset == ds) & (g.model == m) & (g.protocol == "P3") & (g.population == "fam16")].iloc[0]
            span = lambda r: f"{r.macro_f1_min:.2f}--{r.macro_f1_max:.2f}"
            count = lambda r: f"{int(r.free_correct)}/{int(r.free_predictions)}"
            lines.append(" & ".join([label if m == "gcn" else "", MODEL[m],
                                     f3(a.macro_f1), f3(b.macro_f1), span(b),
                                     f3(c.macro_f1), span(c), count(b), count(c)]) + r" \\")
            for pop, r in (("ALL", a), ("FAMP1", b), ("FAMP3", c)):
                put(f"G_F1_{label}_{pop}_{key(m)}", f3(r.macro_f1))
                put(f"G_AUC_{label}_{pop}_{key(m)}", f3(r.roc_auc))
                put(f"G_BA_{label}_{pop}_{key(m)}", f3(r.balanced_accuracy))
                put(f"G_REC_{label}_{pop}_{key(m)}", pct(r.recall_free))
    write_table("graph", lines)
    for pop, prot in (("all23", "P1"), ("fam16", "P1"), ("fam16", "P3")):
        h = g[(g.population == pop) & (g.protocol == prot)]
        tag = {"all23": "ALL", "fam16": "FAM"}[pop] + prot
        for metric, mt in (("macro_f1", "F1"), ("balanced_accuracy", "BA"), ("recall_free", "REC")):
            fmt = pct if metric == "recall_free" else f3
            put(f"G_{mt}_{tag}_MIN", fmt(h[metric].min()))
            put(f"G_{mt}_{tag}_MAX", fmt(h[metric].max()))
    from src.eval.floors import all_infected_floor
    fam = g[(g.population == "fam16")].iloc[0]
    n0 = int(fam.n_free)
    n1 = int(fam.n_graphs) - n0
    put("G_FAM_FREE", str(n0))
    floor = all_infected_floor([1] * n1 + [0] * n0)["macro_f1"]
    put("G_FAM_FLOOR_F1", f3(floor))
    # Family graphs: counts of correct Trojan-free predictions, the range of
    # single repetitions, and the checks behind the statements in the text.
    f16 = g[g.population == "fam16"]
    p1, p3 = f16[f16.protocol == "P1"], f16[f16.protocol == "P3"]
    assert f16.free_predictions.nunique() == 1
    put("G_FREE_PREDICTIONS", str(int(f16.free_predictions.iloc[0])))
    put("G_FREEOK_FAMP1_MAX", str(int(p1.free_correct.max())))
    put("G_FREEOK_FAMP3_MIN", str(int(p3.free_correct.min())))
    put("G_FREEOK_FAMP3_MAX", str(int(p3.free_correct.max())))
    put("G_F1_FAM_REPMIN", f3(f16.macro_f1_min.min()))
    put("G_F1_FAM_REPMAX", f3(f16.macro_f1_max.max()))
    put("G_LABFREE_FAMP3_MIN", pct(p3.share_labelled_free.min()))
    put("G_LABFREE_FAMP3_MAX", pct(p3.share_labelled_free.max()))
    put("G_LABFREE_FAMP1_MIN", pct(p1.share_labelled_free.min()))
    put("G_LABFREE_FAMP1_MAX", pct(p1.share_labelled_free.max()))
    assert (p3.macro_f1 < floor).all(), "a family-holdout mean reaches the floor"
    assert p3.share_labelled_free.min() > p1.share_labelled_free.max()
    for (ds, prot), h in f16.groupby(["dataset", "protocol"]):
        between = h.macro_f1.max() - h.macro_f1.min()
        within = (h.macro_f1_max - h.macro_f1_min).min()
        assert within > between, (ds, prot, within, between)


# -------------------------------------------------------- single split ----
def single_split_tables(put, write_table, cfg):
    s = RES / "summary"
    agg = pd.read_csv(s / "aggregated.csv")
    rq1 = pd.read_csv(s / "rq1_effects.csv")
    rq2 = pd.read_csv(s / "rq2_effects.csv")
    lines = []
    for ds, label, models in (("hero", "HERO", TAB_MODELS),
                              ("pt1721_ast", "AST", ["gcn", "gat", "meanpool_mlp"]),
                              ("pt1721_dfg", "DFG", ["gcn", "gat", "meanpool_mlp"])):
        for m in models:
            cells = [label if m == models[0] else "", MODEL[m]]
            for prot in ("P1", "P2", "P3"):
                r = agg[(agg.dataset == ds) & (agg.model == m) & (agg.protocol == prot)].iloc[0]
                cells.append(f"{f3(r.macro_f1_mean)} $\\pm$ {f3(r.macro_f1_ci95)}")
            for eff in (rq1, rq2):
                r = eff[(eff.dataset == ds) & (eff.model == m)].iloc[0]
                cells.append(f"{sgn(r.diff_pp)} $\\pm$ {f1(r.ci95_pp)}")
                cells.append(pv(r.p_bh))
            lines.append(" & ".join(cells) + r" \\")
        if ds != "pt1721_dfg":
            lines.append(r"\midrule")
    write_table("detail_single_split", lines)
    p4 = pd.read_csv(RES / "extension_summary/p4_aggregated.csv")
    dd = pd.read_csv(RES / "extension_summary/dedup_aggregated.csv")
    eff = pd.read_csv(RES / "extension_summary/p4_effects_vs_p1.csv")
    lines = []
    for m in TAB_MODELS:
        b = dd[(dd.model == m) & (dd.arm == "targeted") & (dd.fraction == 0)].iloc[0]
        cells = [MODEL[m], f"{f3(b.macro_f1_mean)} $\\pm$ {f3(b.macro_f1_ci95)}"]
        for t in (0.999, 0.9995, 0.9999):
            r = p4[(p4.model == m) & np.isclose(p4.threshold, t)].iloc[0]
            e = eff[(eff.model == m) & np.isclose(eff.threshold, t) & (eff.metric == "macro_f1")].iloc[0]
            cells.append(f"{f3(r.macro_f1_mean)} $\\pm$ {f3(r.macro_f1_ci95)}")
            cells.append(pv(e.p_bh))
        lines.append(" & ".join(cells) + r" \\")
    write_table("detail_p4_single", lines)
    tau = pd.read_csv(s / "rq3_tau.csv")
    for ds in ("hero", "pt1721_ast", "pt1721_dfg"):
        for pair in ("P1-P2", "P1-P3"):
            v = tau[(tau.dataset == ds) & (tau.protocols == pair)].kendall_tau.iloc[0]
            put(f"TAU_{key(ds)}_{key(pair)}", f"{v:.2f}".replace("-", "$-$"))
    rq4 = pd.read_csv(s / "rq4_similarity.csv")
    for _, r in rq4.iterrows():
        put(f"RHO_{key(r.dataset)}_{key(r.model)}", f"{r.spearman_rho:.2f}".replace("-", "$-$"))
        put(f"RHOP_{key(r.dataset)}_{key(r.model)}", pv(r.p_bh))
    for tag, sel in (("HERO", rq4.dataset.eq("hero")), ("GRAPH", ~rq4.dataset.eq("hero"))):
        put(f"RHO_{tag}_MIN", sgn(rq4[sel].spearman_rho.min(), 2))
        put(f"RHO_{tag}_MAX", sgn(rq4[sel].spearman_rho.max(), 2))


def build(put, write_table, cfg):
    census_tables(put, write_table, cfg)
    group_tables(put, write_table, cfg)
    unit_tables(put, write_table, cfg)
    comparator_tables(put, write_table, cfg)
    mechanism_numbers(put, write_table, cfg)
    published_tables(put, write_table, cfg)
    removal_tables(put, write_table, cfg)
    independent_tables(put, write_table, cfg)
    graph_tables(put, write_table, cfg)
    single_split_tables(put, write_table, cfg)
    detail_tables(put, write_table, cfg)


def readme_block(root):
    pts = pd.read_csv(RES / "cv_summary/pooled_metrics.csv")
    pts = pts[(pts.unit == "p4_group_0.999") & (pts.threshold_rule == "fixed")]
    rows = ["| Comparator | Population | Model | macro-F1 [95% CI] | ROC-AUC [95% CI] | Trojan-free recall (%) |",
            "|---|---|---|---|---|---|"]
    import yaml
    from src.eval.floors import all_infected_floor
    cfg = yaml.safe_load(open(root / "configs/base.yaml"))
    man = pd.read_csv(root / "data/manifests/hero_cleaning_manifest.csv")
    counts = man.family.value_counts()
    held = counts[counts >= cfg["splits"]["p3_min_family_rows_hero"]].index
    fa = all_infected_floor(man.label)
    fp = all_infected_floor(man[man.family.isin(held)].label)
    label = {"P1": "P1 rows", "PX": "PX exact duplicates", "P2": "P2 design identifiers",
             "P4_0p9999": "P4, tau = 0.9999", "P4_0p9995": "P4, tau = 0.9995",
             "P4_0p999": "P4, tau = 0.999", "P3": "P3 family holdout",
             "P4log_0p999": "P4 on log features, tau = 0.999",
             "P4rank_0p999": "P4 on rank features, tau = 0.999",
             "P4raw_0p999": "P4 on raw features, tau = 0.999",
             "P4euc_0p999": "P4 on Euclidean distance, matched edge count"}
    units = {pop: int(pts[(pts.population == pop)].n_units.iloc[0]) for pop in ("all", "p3")}
    for p in ORDER + SENS:
        pop = "p3" if p == "P3" else "all"
        for m in TAB_MODELS:
            r = pts[(pts.protocol == p) & (pts.model == m) & (pts.population == pop)].iloc[0]
            rows.append(f"| {label[p]} | {fp['n'] if pop == 'p3' else fa['n']} rows "
                        f"| {MODEL[m].replace(chr(92), '')} | {f3(r.macro_f1)} [{f3(r.macro_f1_lo)}, {f3(r.macro_f1_hi)}] "
                        f"| {f3(r.roc_auc)} [{f3(r.roc_auc_lo)}, {f3(r.roc_auc_hi)}] | {pct(r.recall_free)} |")
    block = "\n".join([
        f"HERO, repeated {cfg['cv']['outer_folds']}-fold cross-validation (P3: one fold "
        "per held-out family) with pooled "
        f"out-of-fold predictions ({len(cfg['cv']['repetitions'])} repetitions), fixed "
        "threshold 0.5. Intervals resample the similarity groups at tau = "
        f"{cfg['splits']['p4_primary_threshold']:g} ({units['all']} groups; {units['p3']} "
        "on the P3 rows). Columns: macro-F1 averages the F1 "
        "scores of both classes; ROC-AUC treats Trojan-infected as positive; "
        f"Trojan-free recall is the percentage of the {fa['n_free']} Trojan-free rows "
        f"({fp['n_free']} for P3) predicted Trojan-free. The all-infected classifier "
        f"scores macro-F1 {fa['macro_f1']:.3f} on {fa['n']} rows and "
        f"{fp['macro_f1']:.3f} on the {fp['n']} rows of the held-out families.",
        "", *rows])
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    i, j = text.index(start) + len(start), text.index(end)
    readme.write_text(text[:i] + "\n" + block + "\n" + text[j:], encoding="utf-8", newline="\n")

# ----------------------------------------------------------- detail tables ----
def detail_tables(put, write_table, cfg):
    comp = pd.read_csv(RES / "census/components.csv")
    chain = pd.read_csv(RES / "census/component_chaining.csv")
    lines = []
    for _, r in comp.iterrows():
        c = chain[(chain.threshold == r.threshold) & (chain.group_rank == 1)].iloc[0]
        lines.append(" & ".join([f"{r.threshold:g}", str(int(r.n_components)),
                                 str(int(r.n_p4_groups)), str(int(r.largest_group_rows)),
                                 str(int(r.n_singleton_groups)), str(int(r.n_mixed_label_groups)),
                                 str(int(r.n_groups_with_trojan_free)),
                                 str(int(r.n_groups_spanning_families)),
                                 f"{c.min_within_similarity:.3f}",
                                 pct(c.share_within_pairs_below_threshold)]) + r" \\")
    write_table("detail_components", lines)
    sens = pd.read_csv(RES / "census/representation_sensitivity.csv")
    names = {"cosine_zscore": "cosine, standardized (primary)", "cosine_raw": "cosine, raw",
             "cosine_log1p_zscore": "cosine, log then standardized",
             "cosine_rank_zscore": "cosine, ranks then standardized",
             "euclidean_zscore_matched_edges": "Euclidean, matched edge count"}
    lines = []
    for t in sorted(sens.threshold.unique()):
        for _, r in sens[sens.threshold == t].iterrows():
            lines.append(" & ".join([f"{t:g}" if r.variant == "cosine_zscore" else "",
                                     names[r.variant], f"{int(r.n_edges):,}".replace(",", "{,}"),
                                     str(int(r.n_groups)), str(int(r.largest_group_rows)),
                                     str(int(r.n_mixed_label_groups)),
                                     f"{r.ari_vs_cosine_zscore:.2f}",
                                     pct(r.p1_test_rows_with_neighbour_mean_share)]) + r" \\")
        lines.append(r"\midrule")
    write_table("detail_representation", lines[:-1])
    agg = pd.read_csv(RES / "extension_summary/dedup_aggregated.csv")
    comp2 = pd.read_csv(RES / "extension_summary/dedup_composition.csv")
    lines = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        cm = comp2[comp2.fraction == frac].groupby("arm").mean(numeric_only=True)
        cells = [f"{int(frac * 100)}" + r"\%", f"{cm.loc['targeted', 'n_train']:.0f}"]
        for arm in ("targeted", "control", "family_control"):
            cells.append(cnt(cm.loc[arm, 'remaining_near_pairs_train_test']))
        cells.append(f"{cm.loc['control', 'family_tv_distance_to_targeted']:.2f}")
        cells.append(f"{cm.loc['family_control', 'jaccard_with_targeted_removal']:.2f}")
        for m in TAB_MODELS:
            vals = []
            for arm in ("targeted", "control", "family_control"):
                a = agg[(agg.model == m) & (agg.arm == arm) & (agg.fraction == frac)].iloc[0]
                vals.append(f3(a.macro_f1_mean))
            cells.append("/".join(vals))
        lines.append(" & ".join(cells) + r" \\")
    write_table("detail_removal", lines)
    ec = pd.read_csv(RES / "extension_summary/dedup_target_vs_control.csv")
    ef = pd.read_csv(RES / "extension_summary/dedup_target_vs_family_control.csv")
    lines = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        cm = comp2[comp2.fraction == frac].groupby("arm").test_rows_with_near_neighbor_remaining.mean()
        expo = "/".join(f1(cm.loc[a]) for a in ("targeted", "control", "family_control"))
        for k, m in enumerate(TAB_MODELS):
            cells = [f"{int(frac * 100)}" + r"\%" if k == 0 else "", expo if k == 0 else "", MODEL[m]]
            for eff in (ec, ef):
                e = eff[(eff.model == m) & (eff.fraction == frac) & (eff.metric == "macro_f1")].iloc[0]
                cells += [f"{sgn(e.difference_pp)} $\\pm$ {f1(e.ci95_pp)}", pv(e.p_bh)]
            lines.append(" & ".join(cells) + r" \\")
        if frac != 1.0:
            lines.append(r"\midrule")
    write_table("detail_removal_contrasts", lines)

    # Trojan-free rows with and without an identical Trojan-free twin: share of
    # repetitions in which each group is predicted Trojan-free.
    det = pd.read_csv(RES / "cv_summary/free_row_detection_summary.csv")
    lines = []
    for p in ORDER + SENS:
        if p == SENS[0]:
            lines.append(r"\midrule")
        cells = [COMP[p]]
        for m in TAB_MODELS:
            g = det[(det.protocol == p) & (det.model == m)].set_index("identical_free_twin")
            cells.append(f"{pct(g.loc[True, 'mean'])}/{pct(g.loc[False, 'mean'])}")
        lines.append(" & ".join(cells) + r" \\")
    n = det[(det.protocol == "P1") & (det.model == "rf")].set_index("identical_free_twin")
    n3 = det[(det.protocol == "P3") & (det.model == "rf")].set_index("identical_free_twin")
    put("DETAIL_TWIN_ROWS", str(int(n.loc[True, "count"])))
    put("DETAIL_OTHER_FREE_ROWS", str(int(n.loc[False, "count"])))
    put("DETAIL_OTHER_FREE_ROWS_P3", str(int(n3.loc[False, "count"])))
    write_table("detail_rowmech", lines)

    # Pooled and within-family ROC-AUC.
    wf = pd.read_csv(RES / "cv_summary/within_family_auc.csv")
    lines = []
    for pop, prots in (("all", ORDER[:-1] + SENS), ("p3", ORDER)):
        for p in prots:
            cells = [COMP[p] + (" (P3 rows)" if pop == "p3" else "")]
            for m in TAB_MODELS:
                r = wf[(wf.protocol == p) & (wf.model == m) & (wf.population == pop)].iloc[0]
                cells.append(f"{f3(r.pooled_auc)}/{f3(r.within_family_auc)}")
            lines.append(" & ".join(cells) + r" \\")
        if pop == "all":
            lines.append(r"\midrule")
    for pop in ("all", "p3"):
        nf = wf[wf.population == pop].families_with_both_classes.unique()
        assert len(nf) == 1
        put(f"WF_NFAM_{pop.upper()}_DETAIL", str(int(nf[0])))
    write_table("detail_within_family", lines)

    # Independent release: contrasts against P1 with module families as units.
    con = pd.read_csv(RES / "independent/contrasts_vs_p1.csv")
    pts = pd.read_csv(RES / "independent/pooled_metrics.csv")
    pts = pts[pts.threshold_rule == "fixed"]
    lines = []
    for p in ["PX", "P4_0p999", "P3"]:
        for m in TAB_MODELS:
            cells = [(COMP[p] if p != "P3" else "P3 module-family holdout") if m == "logreg"
                     else "", MODEL[m]]
            for metric in ("macro_f1", "roc_auc"):
                c = con[(con.comparator == p) & (con.model == m) & (con.metric == metric)
                        & (con.threshold_rule == "fixed")].iloc[0]
                cells += [ci_pp(c.diff_p1_minus_comparator, c.diff_lo, c.diff_hi), pv(c.p_bh)]
            r1 = pts[(pts.protocol == "P1") & (pts.model == m)].iloc[0]
            r2 = pts[(pts.protocol == p) & (pts.model == m)].iloc[0]
            cells.append(f"{pct(r1.recall_free)}/{pct(r2.recall_free)}")
            lines.append(" & ".join(cells) + r" \\")
        if p != "P3":
            lines.append(r"\midrule")
    put("IND_UNITS", str(int(pts.n_units.iloc[0])))
    assert pts.n_units.nunique() == 1
    write_table("detail_independent", lines)

    # Average precision of the Trojan-free class with group-bootstrap intervals.
    pm = pd.read_csv(RES / "cv_summary/pooled_metrics.csv")
    pm = pm[(pm.unit == "p4_group_0.999") & (pm.threshold_rule == "fixed")]
    lines = []
    for p in ORDER + SENS:
        if p == SENS[0]:
            lines.append(r"\midrule")
        pop = "p3" if p == "P3" else "all"
        cells = [COMP[p]]
        for m in TAB_MODELS:
            r = pm[(pm.protocol == p) & (pm.model == m) & (pm.population == pop)].iloc[0]
            cells.append(f"{f3(r.pr_auc_free)} [{f3(r.pr_auc_free_lo)}, {f3(r.pr_auc_free_hi)}]")
        lines.append(" & ".join(cells) + r" \\")
    write_table("detail_ap", lines)

    # PT1721: means and ranges over the five repetitions.
    g = pd.read_csv(RES / "graph_cv_summary/pooled_metrics.csv")
    lines = []
    for ds, label in (("pt1721_ast", "AST"), ("pt1721_dfg", "DFG")):
        for m in ["gcn", "gat", "meanpool_mlp"]:
            cells = [label if m == "gcn" else "", MODEL[m]]
            for metric in ("macro_f1", "roc_auc"):
                for prot, popn in (("P1", "all23"), ("P1", "fam16"), ("P3", "fam16")):
                    r = g[(g.dataset == ds) & (g.model == m) & (g.protocol == prot)
                          & (g.population == popn)].iloc[0]
                    cells.append(f"{f3(r[metric])} ({f3(r[metric + '_min'])}--{f3(r[metric + '_max'])})")
            lines.append(" & ".join(cells) + r" \\")
    write_table("detail_graph", lines)
    fam_p1 = g[(g.protocol == "P1") & (g.population == "fam16")]
    put("G_F1_FAMP1_REPMAX", f3(fam_p1.macro_f1_max.max()))

    # Deviations of the released-pipeline replication from the 2020 code.
    dev = json.load(open(RES / "published/deviations.json"))

    def tex_escape(s):
        for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                     ("#", r"\#"), ("->", r"$\rightarrow$")):
            s = s.replace(a, b)
        return re.sub(r"'([^']*)'", r"`\1'", s)

    write_table("detail_deviations", [r"\item " + tex_escape(d) + "." for d in dev["deviations"]],
                rule=False)

