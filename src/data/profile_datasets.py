"""Write data/interim/<name>_profile.json for every dataset."""
import json
import sys
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.load import load_hero, load_pt1721, family_of, CANON  # noqa: E402
import yaml  # noqa: E402


def subset_check(main_path, main_df):
    """Count rows of the smaller data_*.xlsx files that occur in the main table
    with identical circuit identifier, label, and feature values."""
    feats = [c for c in main_df.columns if c not in ("Circuit", "Label")]
    keys = {(str(c), str(l), np.asarray(r, dtype=np.float64).tobytes())
            for c, l, r in zip(main_df["Circuit"], main_df["Label"],
                               np.where(main_df[feats].isna(), -np.inf,
                                        main_df[feats].to_numpy(np.float64)))}
    result = {}
    for path in sorted(pathlib.Path(main_path).parent.glob("data_*.xlsx")):
        sub = pd.read_excel(path)
        assert list(sub.columns) == list(main_df.columns), path.name
        vals = np.where(sub[feats].isna(), -np.inf, sub[feats].to_numpy(np.float64))
        found = sum((str(c), str(l), np.asarray(r).tobytes()) in keys
                    for c, l, r in zip(sub["Circuit"], sub["Label"], vals))
        result[path.name] = {"rows": int(len(sub)), "rows_in_main_table": int(found)}
    return result


def profile_hero(cfg, out):
    d = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    df = pd.read_excel(ROOT / cfg["data"]["extracted"]["hero"])
    prof = {
        "n_rows": int(len(df)),
        "columns_verbatim": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "class_balance": {"Trojan Infected": int(d["y"].sum()),
                          "Trojan Free": int((1 - d["y"]).sum())},
        "missing_per_column": {c: int(v) for c, v in df.isna().sum().items() if v > 0},
        "n_distinct_designs": int(len(set(d["design_id"]))),
        "n_distinct_families": int(len(set(d["family"]))),
        "design_identifier_recovery": "`Circuit` column, quotes stripped, canonicalized "
                                      "(lowercase, non-alphanumeric -> _)",
        "family_recovery": "Trojan suffix -T<digits> stripped from canonical design id",
        "duplicate_design_ids": sorted({x for x in d["design_id"].tolist()
                                        if list(d["design_id"]).count(x) > 1}),
    }
    prof["subset_files"] = subset_check(ROOT / cfg["data"]["extracted"]["hero"], df)
    json.dump(prof, open(out / "hero_profile.json", "w"), indent=1)
    fams = pd.DataFrame({"design_id": d["design_id"], "family": d["family"]})
    fams.drop_duplicates().sort_values(["family", "design_id"]).to_csv(
        ROOT / "data/manifests/families.csv", index=False)
    return prof


def profile_pt1721(cfg, out, which):
    d = load_pt1721(ROOT / cfg["data"]["extracted"][which], which)
    observed_node_types = {
        int(value)
        for graph in d["graphs"]
        for value in graph.x.reshape(-1).tolist()
    }
    prof = {
        "n_graphs": len(d["graphs"]),
        "node_feature": "integer node-type id (no continuous features supplied)",
        "node_type_vocab": d["vocab"],
        "node_type_id_range_size": d["vocab"],
        "distinct_node_types_observed": len(observed_node_types),
        "node_counts": [int(g.x.shape[0]) for g in d["graphs"]],
        "edge_counts": [int(g.edge_index.shape[1]) for g in d["graphs"]],
        "class_balance": {"TjIn": int(d["y"].sum()), "TjFree": int((1 - d["y"]).sum())},
        "n_distinct_designs": int(len(set(d["design_id"]))),
        "families": {f: int((d["family"] == f).sum()) for f in sorted(set(d["family"]))},
        "design_identifier_recovery": "`hw_name` attribute of each pickled PyG Data object",
        "note_200d_vectors": "AST3/vectors.tsv and DFG3/vectors.tsv are 23x200 "
                             "graph-level embeddings (one row per design), not node "
                             "features; models here operate on the raw graphs.",
    }
    json.dump(prof, open(out / f"{which}_profile.json", "w"), indent=1)
    return prof


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    out = ROOT / "data/interim"
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/manifests").mkdir(parents=True, exist_ok=True)
    a = profile_hero(cfg, out)
    b = profile_pt1721(cfg, out, "pt1721_ast")
    c = profile_pt1721(cfg, out, "pt1721_dfg")
    print(json.dumps({"hero_rows": a["n_rows"], "hero_designs": a["n_distinct_designs"],
                      "hero_families": a["n_distinct_families"],
                      "ast_graphs": b["n_graphs"], "dfg_graphs": c["n_graphs"]}, indent=1))


if __name__ == "__main__":
    main()
