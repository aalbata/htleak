"""Dataset loaders. Each returns a dict with raw arrays plus design/family ids.

Design identifiers, verbatim provenance:
  HERO     -> `Circuit` column of HEROdata2.xlsx (quoted strings, stripped).
  PT1721   -> `hw_name` attribute of each pickled PyG Data object.
Families are derived from design names by lower-casing them and removing the
Trust-Hub Trojan suffix (`-T` followed by digits) with everything after it; the
resulting table is written to data/manifests/families.csv for hand inspection.
"""
import re
import pickle
import numpy as np
import pandas as pd

CANON = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).strip().strip("'").lower()).strip("_")


def family_of(design_canon: str) -> str:
    return re.sub(r"_t\d+.*$", "", design_canon)


def load_hero(path):
    df = pd.read_excel(path)
    label_col, group_col = "Label", "Circuit"
    feat_cols = [c for c in df.columns if c not in (label_col, group_col)]
    y = (df[label_col].astype(str).str.contains("Infected")).astype(int).to_numpy()
    design = np.array([CANON(c) for c in df[group_col]])
    fam = np.array([family_of(d) for d in design])
    X = df[feat_cols].to_numpy(dtype=np.float64)
    return {"name": "hero", "kind": "tabular", "X": X, "y": y,
            "design_id": design, "family": fam, "feature_names": feat_cols,
            "label_mapping": {"Trojan Free": 0, "Trojan Infected": 1}}


def load_pt1721(path, name):
    graphs = pickle.load(open(path, "rb"))
    y = np.array([1 if g.hw_type == "TjIn" else 0 for g in graphs])
    design = np.array([CANON(g.hw_name) for g in graphs])
    fam = np.array([family_of(d) for d in design])
    vocab = int(max(int(g.x.max()) for g in graphs)) + 1
    return {"name": name, "kind": "graph", "graphs": graphs, "y": y,
            "design_id": design, "family": fam, "vocab": vocab,
            "label_mapping": {"TjFree": 0, "TjIn": 1}}



def graph_type_histogram(graphs, vocab):
    """Edge-blind representation: per-graph node-type distribution plus log
    node count."""
    H = np.zeros((len(graphs), vocab + 1), dtype=np.float64)
    for i, g in enumerate(graphs):
        ids = g.x.numpy().astype(int)
        counts = np.bincount(ids, minlength=vocab).astype(np.float64)
        H[i, :vocab] = counts / max(len(ids), 1)
        H[i, vocab] = np.log(len(ids))
    return H
