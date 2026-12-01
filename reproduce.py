"""Reproduce the HTLeak study.

  python reproduce.py --full       every stage from the public source archives
  python reproduce.py --fast       figures, tables, and numbers from shipped results
  python reproduce.py --compare DIR
                                   compare results/ with a reference copy in DIR
  python reproduce.py --stage NAME run one stage of the full path

Thread limits are set before any numerical library is imported by a stage.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tarfile
import time

ROOT = pathlib.Path(__file__).resolve().parent
THREAD_ENV = {"LOKY_MAX_CPU_COUNT": "12", "OMP_NUM_THREADS": "12",
              "MKL_NUM_THREADS": "12", "OPENBLAS_NUM_THREADS": "12",
              "NUMEXPR_NUM_THREADS": "12", "PYTHONWARNINGS": "ignore"}


def py(*args):
    env = {**os.environ, **THREAD_ENV}
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)


def extract_archives():
    raw = ROOT / "data" / "raw"
    destination = raw / "extracted"
    destination.mkdir(parents=True, exist_ok=True)
    for archive in sorted(raw.glob("*.tar.gz")):
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(destination, filter="data")


FIGURES = [
    ("figures_study", ["src/viz/study_figure.py"]),
    ("figures_main", ["src/viz/paper_figures.py"]),
    ("figures_single_split", ["src/viz/figures.py"]),
    ("figures_extension", ["src/viz/extension_figures.py"]),
]
TABLES = [("tables_and_numbers", ["src/paper/make_tables.py"])]

FULL = [
    ("acquire", ["src/data/acquire.py"]),
    ("extract", extract_archives),
    ("profile", ["src/data/profile_datasets.py"]),
    ("tests", ["-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]),
    ("census", ["src/audit/census.py"]),
    ("family_checks", ["src/audit/family_checks.py"]),
    ("single_split", ["src/run.py"]),
    ("single_split_aggregate", ["src/aggregate.py"]),
    ("pr_curves", ["src/viz/build_pr_curve_points.py"]),
    ("p4_and_removal", ["src/run_p4_dedup.py", "--stage", "all"]),
    ("extension_aggregate", ["src/audit/aggregate_extension.py"]),
    ("cv_hero", ["src/run_cv.py"]),
    ("cv_graph", ["src/run_graph_cv.py"]),
    ("published_pipeline", ["src/published/kalais_case_study.py"]),
    ("released_pipeline_analysis", ["src/analysis/released_pipeline_analysis.py"]),
    ("independent_release", ["src/independent/run_rtl.py", "--stage", "all"]),
    ("contamination", ["src/analysis/comparator_contamination.py"]),
    ("cv_analysis", ["src/analysis/cv_analysis.py"]),
    ("row_mechanism", ["src/analysis/row_mechanism.py"]),
    ("within_family", ["src/analysis/within_family.py"]),
    ("evaluation_units", ["src/analysis/evaluation_units.py"]),
    ("graph_analysis", ["src/analysis/graph_cv_analysis.py"]),
    *FIGURES,
    *TABLES,
]


def run_stage(name, action):
    t0 = time.time()
    print(f"[{name}] start", flush=True)
    if callable(action):
        action()
    else:
        py(*action)
    print(f"[{name}] done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--full", action="store_true")
    group.add_argument("--fast", action="store_true")
    group.add_argument("--compare", metavar="DIR")
    group.add_argument("--stage", choices=[name for name, _ in FULL])
    args = ap.parse_args()
    if args.full:
        results = ROOT / "results"
        if results.exists() and any(results.iterdir()):
            sys.exit("results/ is not empty; resumable stages would reuse its files. "
                     "Move it aside first, for example: Move-Item results results_shipped")
        for name, action in FULL:
            run_stage(name, action)
    elif args.fast:
        for name, action in FIGURES + TABLES:
            run_stage(name, action)
        py("src/paper/check_release.py", "--outputs")
    elif args.compare:
        py("src/paper/compare_results.py", args.compare)
    else:
        run_stage(args.stage, dict(FULL)[args.stage])


if __name__ == "__main__":
    main()
