"""Generate every table body and every number reported in the article, and the
additional detail tables, from the result files.

Outputs
  results/paper/numbers.json     key -> formatted string used in the text
  results/paper/tables/*.tex     table bodies (booktabs rows) for \\input
  README.md                      results block between the RESULTS markers

Formatting: metrics in [0, 1] with three decimals, percentages and
percentage points with one decimal, p-values with three decimals or as
"<0.001". Every value is rounded once, from full-precision results.
"""
from __future__ import annotations

import inspect
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.floors import all_infected_floor  # noqa: E402

RES = ROOT / "results"
OUT = RES / "paper"
TAB = OUT / "tables"
PYTHON_VERSION = "3.12"   # interpreter series of the pinned environment
N = {}
ORIGIN = {}
SOURCES = {
    "data_numbers": "data/interim/*_profile.json; results/census/duplicates.json; "
                    "results/census/components.csv; data/manifests/hero_cleaning_manifest.csv; "
                    "configs/base.yaml; requirements.txt",
    "floors": "data/manifests/hero_cleaning_manifest.csv (labels); src/eval/floors.py",
    "census_tables": "results/census/*; results/independent/census.json; "
                     "results/independent/contamination_summary.csv; "
                     "results/cv_summary/contamination_summary.csv",
    "group_tables": "results/census/group_structure.csv; results/census/free_row_groups.csv; "
                    "results/census/family_checks.json; "
                    "data/manifests/hero_cleaning_manifest.csv; "
                    "data/manifests/hero_p3_families.json",
    "unit_tables": "results/cv_summary/evaluation_units.csv; resampling_units.csv; "
                   "p3_family_outcomes.csv",
    "comparator_tables": "results/cv_summary/pooled_metrics.csv; "
                         "results/cv_summary/contrasts_vs_p1.csv; "
                         "results/cv_summary/contamination_summary.csv; "
                         "results/cv_summary/validation_thresholds.csv; "
                         "results/cv/comparator_groups.csv; "
                         "results/cv_summary/evaluation_units.csv",
    "mechanism_numbers": "results/cv_summary/free_row_detection.csv; "
                         "results/cv_summary/within_family_auc.csv; "
                         "results/cv/predictions/P3_rep*.parquet",
    "published_tables": "results/published/kalais_case_study.csv; mlp_seed_spread.csv; "
                        "deviations.json; corrected_intervals.csv; duplication_facts.json",
    "removal_tables": "results/extension_summary/dedup_*.csv; extension_per_run.csv; "
                      "data/manifests/split_hero_dedup_target_f0p00_seed*.json",
    "independent_tables": "results/independent/pooled_metrics.csv; contrasts_vs_p1.csv; "
                          "contamination_summary.csv; class_recall.csv; "
                          "sibling_exposure.csv; sibling_example.json",
    "graph_tables": "results/graph_cv_summary/pooled_metrics.csv",
    "single_split_tables": "results/summary/*.csv; results/extension_summary/p4_*.csv",
    "detail_tables": "results/census/*; results/extension_summary/*; "
                     "results/independent/*; results/cv_summary/pooled_metrics.csv; "
                     "results/graph_cv_summary/pooled_metrics.csv; "
                     "results/published/deviations.json",
}


def f3(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def f2(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def f1(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"


def pct(x):
    return f1(100 * x)


def pv(p):
    if p is None or np.isnan(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def signed_pp(x):
    v = 100 * x
    s = f"{abs(v):.1f}"
    return s if round(v, 1) >= 0 else "$-$" + s


def put(key, value):
    if key in N and N[key] != value:
        raise ValueError(f"conflicting values for {key}: {N[key]} vs {value}")
    N[key] = value
    caller = inspect.stack()[1].function
    ORIGIN[key] = caller


def write_table(name, lines, rule=True):
    """Write table rows followed by the closing rule; \\bottomrule must sit in
    the same file because it cannot follow \\input inside a tabular. With
    rule=False the lines are written as they are (for example list items)."""
    TAB.mkdir(parents=True, exist_ok=True)
    tail = [r"\bottomrule"] if rule else []
    (TAB / f"{name}.tex").write_text("\n".join(list(lines) + tail) + "\n",
                                     encoding="utf-8", newline="\n")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- data ----
def data_numbers(cfg):
    hero = load_json(ROOT / "data/interim/hero_profile.json")
    ast = load_json(ROOT / "data/interim/pt1721_ast_profile.json")
    dfg = load_json(ROOT / "data/interim/pt1721_dfg_profile.json")
    dup = load_json(RES / "census/duplicates.json")
    put("HERO_ROWS", str(hero["n_rows"]))
    put("HERO_FEATURES", str(dup["n_features"]))
    put("HERO_INFECTED", str(hero["class_balance"]["Trojan Infected"]))
    put("HERO_FREE", str(hero["class_balance"]["Trojan Free"]))
    put("HERO_DESIGNS", str(hero["n_distinct_designs"]))
    put("HERO_FAMILIES", str(hero["n_distinct_families"]))
    sub = hero["subset_files"]
    assert all(v["rows"] == v["rows_in_main_table"] for v in sub.values())
    put("HERO_SUBSET_ROWS", str(sum(v["rows"] for v in sub.values())))
    put("HERO_DISTINCT_VECTORS", str(dup["n_distinct_feature_vectors"]))
    put("HERO_EXACT_PAIRS", str(dup["exact_duplicate_pairs"]))
    put("HERO_EXACT_CROSS_DESIGN", str(dup["exact_pairs_different_design_id"]))
    put("HERO_EXACT_MIXED", str(dup["exact_pairs_different_label"]))
    put("HERO_NEAR_PAIRS", f"{dup['near_duplicate_pairs']['0.999']:,}".replace(",", "{,}"))
    put("PT_GRAPHS", str(ast["n_graphs"]))
    put("PT_AST_TYPES", str(ast["distinct_node_types_observed"]))
    put("PT_DFG_TYPES", str(dfg["distinct_node_types_observed"]))
    put("PT_INFECTED", str(ast["class_balance"]["TjIn"]))
    put("PT_FREE", str(ast["class_balance"]["TjFree"]))
    singles = sum(1 for f, n in ast["families"].items() if n == 1)
    put("PT_SINGLETON_FREE", str(singles))
    put("PT_FAMILIES", str(len(ast["families"])))
    put("PT_FAM_GRAPHS", str(ast["families"]["rs232"] + ast["families"]["pic16f84"]))
    put("TAU_PRIMARY", f"{cfg['splits']['p4_primary_threshold']:g}")
    put("TAU_LIST", ", ".join(f"{t:g}" for t in cfg["splits"]["p4_sensitivity_thresholds"]
                              if t != cfg["splits"]["p4_primary_threshold"]))
    put("CV_K", str(cfg["cv"]["outer_folds"]))
    put("CV_R", str(len(cfg["cv"]["repetitions"])))
    put("BOOT_B", f"{cfg['inference']['bootstrap_replicates']:,}".replace(",", "{,}"))
    fam = pd.read_csv(ROOT / "data/manifests/families.csv")
    counts = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv").family.value_counts()
    held = counts[counts >= cfg["splits"]["p3_min_family_rows_hero"]]
    put("P3_FAMILIES", str(len(held)))
    put("P3_MIN_ROWS", str(cfg["splits"]["p3_min_family_rows_hero"]))
    put("P3_SMALL_FAMILIES", str(len(counts) - len(held)))
    put("P3_SMALL_ROWS", str(int(counts.sum() - held.sum())))
    put("P3_ROWS", str(int(held.sum())))
    comp = pd.read_csv(RES / "census/components.csv").set_index("threshold")
    put("UNITS_PRIMARY", str(int(comp.loc[cfg["splits"]["p4_primary_threshold"], "n_p4_groups"])))
    put("UNITS_FAMILY", str(hero["n_distinct_families"]))
    # Software environment and pinned data versions quoted in the article.
    pins = dict(line.strip().split("==") for line in
                (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if "==" in line)
    put("ENV_PYTHON", PYTHON_VERSION)
    put("ENV_NUMPY", pins["numpy"])
    put("ENV_SKLEARN", pins["scikit-learn"])
    put("ENV_XGBOOST", pins["xgboost"])
    put("ENV_TORCH", pins["torch"])
    put("ENV_PYG", pins["torch-geometric"])
    commits = {s["name"]: s["commit"] for s in cfg["data"]["sources"]}
    put("DATA_HERO_COMMIT", commits["Kkalais_Hardware-Trojan-Detection"][:7])
    put("DATA_PT_COMMIT", commits["PT1721_Hardware-Trojan-Detection"][:7])
    return fam


def floors():
    man = pd.read_csv(ROOT / "data/manifests/hero_cleaning_manifest.csv")
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    counts = man.family.value_counts()
    held = counts[counts >= cfg["splits"]["p3_min_family_rows_hero"]].index
    fa = all_infected_floor(man.label.to_numpy())
    f3p = all_infected_floor(man[man.family.isin(held)].label.to_numpy())
    put("FLOOR_F1_ALL", f3(fa["macro_f1"]))
    put("FLOOR_ACC_ALL", f3(fa["accuracy"]))
    put("FLOOR_F1_P3", f3(f3p["macro_f1"]))
    put("FREE_PREV_ALL", f3(fa["free_prevalence"]))
    return fa, f3p


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    OUT.mkdir(parents=True, exist_ok=True)
    data_numbers(cfg)
    floors()
    import src.paper.tables_results as tr
    tr.build(put, write_table, cfg)
    # Word forms of single-digit counts for the prose.
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    for k, v in list(N.items()):
        if isinstance(v, str) and v.isdigit() and len(v) == 1:
            N[k + "_W"] = words[int(v)]
            N[k + "_WC"] = words[int(v)].capitalize()
            ORIGIN[k + "_W"] = ORIGIN[k + "_WC"] = ORIGIN[k]
    # Values that the text states in words ("none", "one",
    # "three", "seven") rather than through a filled number.
    for key, value in (("KAL_NOTWIN_FREE", "0"), ("GROUPED_ABOVE_COUNT", "0"),
                       ("GROUPED_ABOVE_COUNT_FAM", "0"), ("SIMFAM_ABOVE_FIXED", "0"),
                       ("SIMFAM_ABOVE_VALIDATION", "0"), ("RMF_NSIG", "4"), ("NSIG_AUC", "0"),
                       ("KAL_N_DEVIATIONS", "7"), ("KAL_MLP_SEEDS", "20"),
                       ("KAL_MLP_N_ABOVE_REPORTED", "20"), ("RM_NSEEDS", "20"),
                       ("IND_RECI_P4_LT_P1_N", "4"), ("IND_RECI_P3_LT_P1_N", "4"),
                       ("IND_SIB_FREE_NEAR_MAX", "0.0"), ("IND_EX_FREEOK_P1_LOGREG", "0"),
                       ("IND_EX_FREEOK_P1_RF", "0"), ("IND_EX_FREEOK_P1_MLP", "0"),
                       ("IND_EX_FREEOK_P1_XGB", "5"), ("IND_EX_FREEOK_P3_XGB", "5"),
                       ("IND_EX_FREEOK_P3_LOGREG", "0"), ("IND_EX_REPS_P1_RF", "5"),
                       ("IND_EX_POOL_P3", "0.0"), ("G_FREE_PREDICTIONS", "10"),
                       ("FO_CELLS", "40"), ("FO_FREE_REPS", "5"),
                       ("NSIG_AUC_FAM_NEG", "1"), ("HERO_EXACT_MIXED", "0"),
                       ("P1_ABOVE_LIST", "RF"), ("FREE_TWIN_FAMILY_COUNT", "3"),
                       ("PT_SINGLETON_FREE", "7"), ("PT_FREE", "9"), ("G_FAM_FREE", "2"),
                       ("CV_R", "5"),
                       ("KAL_SPLIT_SEEDS", "5"), ("GROUPED_ABOVE_VAL", "3"),
                       ("GROUPED_ABOVE_VAL_LIST", "LR under exact-duplicate grouping, RF under "
                        "exact-duplicate grouping, RF under identifier grouping"),
                       ("P1_ABOVE_VAL_LIST", "RF and XGBoost"), ("RM_EXPO_TGT_100", "0.0"),
                       ("IND_PX_SIG_LIST", "LR and MLP"), ("IND_REC_P3_GT_P1_N", "4"),
                       ("IND_REC_P3_GT_P4_N", "4"), ("KAL_CP3_ABOVE_N", "0"),
                       ("KAL_CP4_ABOVE_LIST", "the $k$-nearest-neighbour classifier and the MLP"),
                       ("KAL_CP1_LOWACC_LIST", "the support vector machine and LR"),
                       ("P3_FAMILIES", "10"), ("KAL_N_EXACT", "5"), ("FRG_PART", "1"),
                       ("FAMCHK_NN_OTHER", "1"), ("SENS_ABOVE_FIXED", "0"),
                       ("NSIG_F1_BOTH_UNITS", "3"), ("NSIG_AUC_FAM", "3"),
                       ("SIG_F1_FAMILY_ONLY", "RF under family holdout"),
                       ("SIG_F1_GROUP_ONLY", "XGBoost under P4 at $\\tau=0.9999$"),
                       ("KAL_CP4_CIABOVE_N", "1"), ("KAL_CP3_CIABOVE_N", "0"),
                       ("KAL_CP4_CIABOVE_LIST", "the $k$-nearest-neighbour classifier"),
                       ("IND_ABOVE_FLOOR_FIXED", "16"), ("IND_ABOVE_FLOOR_VALIDATION", "16"),
                       ("IND_LEVELS_FIXED", "16"), ("IND_LEVELS_VALIDATION", "16"),
                       ("IND_VAL_NDECREASE", "12"), ("IND_VAL_NTESTS", "12"),
                       ("IND_DRECF_P4_NEXCL", "0"),
                       ("IND_DRECF_P3_EXCL_LIST", "LR, RF, and the MLP"),
                       ("IND_EX_VARIANTS", "10"), ("IND_EX_VARN_P3_LOGREG", "50"),
                       ("GS_999_IDONLY_ROW_FAMILY", "S15850"), ("RM_TEST_FREE", "3"),
                       ("UNITS_FAMILY_INF", "18"), ("UNITS_FAMILY_P3_INF", "10")):
        assert N[key] == value, f"{key} is {N[key]}, the text assumes {value}"
    with open(OUT / "numbers.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(sorted(N.items())), f, indent=1, ensure_ascii=False)
    register = [{"key": k, "value": N[k], "generator": f"src/paper/*.py:{ORIGIN[k]}",
                 "sources": SOURCES.get(ORIGIN[k], "")} for k in sorted(N)]
    pd.DataFrame(register).to_csv(OUT / "number_register.csv", index=False,
                                  lineterminator="\n")
    tr.readme_block(ROOT)
    print(f"{len(N)} numbers and {len(list(TAB.glob('*.tex')))} tables written")


if __name__ == "__main__":
    main()
