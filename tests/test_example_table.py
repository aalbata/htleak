"""Checks for the example that audits a user-supplied table."""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.audit_table import audit, main  # noqa: E402


def synthetic_table(seed=0):
    """Six base designs with twenty near copies each and one label per base."""
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(6, 8)) * 5
    rows, labels, names = [], [], []
    for b, base in enumerate(bases):
        for v in range(20):
            rows.append(base + rng.normal(scale=1e-4, size=8))
            labels.append("clean" if b < 3 else "infected")
            names.append(f"base{b}_v{v}")
    table = pd.DataFrame(rows, columns=[f"f{j}" for j in range(8)])
    table["label"] = labels
    table["design"] = names
    return table


def test_group_folds_remove_near_duplicates_of_a_user_table(tmp_path):
    source = tmp_path / "table.csv"
    target = tmp_path / "groups.csv"
    synthetic_table().to_csv(source, index=False)
    summary = main([str(source), "--label", "label", "--id", "design", "--folds", "3",
                    "--out", str(target)])
    assert summary["rows"] == 120 and summary["groups"] == 6
    assert summary["largest_group_rows"] == 20
    assert summary["test_rows_with_training_neighbour_random_folds"] == 1.0
    assert summary["test_rows_with_training_neighbour_group_folds"] == 0.0
    written = pd.read_csv(target)
    assert len(written) == 120
    assert (written.groupby("group").group_fold.nunique() == 1).all()
    assert written.groupby("group").random_fold.nunique().max() > 1


def test_identifier_joins_dissimilar_rows():
    table = synthetic_table(1)
    table.loc[table.design == "base5_v0", "design"] = "base0_v0"
    X = table[[f"f{j}" for j in range(8)]].to_numpy()
    y = (table.label == "infected").astype(int).to_numpy()
    summary, rows = audit(X, y, table.design.to_numpy(), n_folds=2)
    assert summary["groups"] == 5 and summary["largest_group_rows"] == 40
    joined = rows[rows.design_id == "base0_v0"].group
    assert joined.nunique() == 1
