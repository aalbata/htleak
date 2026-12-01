"""Compare result files in results/ with a reference copy.

usage: python src/paper/compare_results.py REFERENCE_DIR [--tol 1e-9]

Compares every CSV, JSON, and Parquet file present in both trees. Numeric
columns must agree within the absolute tolerance; other columns must be equal.
Columns that record wall-clock time, generation time, run identifiers, or the
chosen hyperparameter configuration are ignored.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
IGNORE = {"seconds", "wall_seconds", "train_seconds", "infer_seconds",
          "training_seconds", "inference_seconds",
          "generated_utc", "run_id", "chosen_config"}
# Hashes of per-run artifacts that embed wall-clock timings and paths.
SKIP_FILES = {"trace_index.csv", "trace.json", "OUTPUT_SHA256.json"}


def frame(path):
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return None


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in IGNORE:
                continue
            out.update(flatten(v, f"{prefix}{k}."))
        return out
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}{i}."))
        return out
    return {prefix: obj}


def compare_frames(a, b, tol):
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return "shape or columns differ"
    for c in a.columns:
        if c in IGNORE:
            continue
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            diff = np.where(both_nan, 0.0, np.abs(xv - yv))
            if np.nanmax(np.where(np.isnan(diff), np.inf, diff), initial=0) > tol:
                return f"column {c}: max difference {np.nanmax(diff):.3g}"
        elif not x.astype(str).equals(y.astype(str)):
            return f"column {c} differs"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    ref = pathlib.Path(args.reference).resolve()
    cur = ROOT / "results"
    checked, problems = 0, []
    for p in sorted(ref.rglob("*")):
        if p.suffix not in (".csv", ".json", ".parquet") or not p.is_file():
            continue
        if p.name in SKIP_FILES:
            continue
        rel = p.relative_to(ref)
        q = cur / rel
        if not q.exists():
            problems.append(f"{rel}: missing")
            continue
        checked += 1
        if p.suffix == ".json":
            a, b = flatten(json.loads(p.read_text())), flatten(json.loads(q.read_text()))
            bad = [k for k in set(a) | set(b) if not (
                k in a and k in b and (a[k] == b[k] or (isinstance(a[k], (int, float))
                                                        and isinstance(b[k], (int, float))
                                                        and abs(a[k] - b[k]) <= args.tol)))]
            if bad:
                problems.append(f"{rel}: {len(bad)} fields differ, e.g. {sorted(bad)[:3]}")
        else:
            msg = compare_frames(frame(p), frame(q), args.tol)
            if msg:
                problems.append(f"{rel}: {msg}")
    print(f"{checked} files compared with tolerance {args.tol:g}; {len(problems)} differ")
    for msg in problems:
        print("  ", msg)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
