# HTLeak

HTLeak is an evaluation protocol and open toolkit for machine-learning
hardware-Trojan detection. It measures how much of the performance reported on
three public benchmark releases depends on related designs appearing on both
sides of a train/test split, and it provides the comparators, leakage
assertions, diagnostics, and split manifests needed to evaluate detectors on
those releases without that dependence.

It accompanies the article "Evaluation Protocols and Design Leakage in
Machine-Learning Hardware-Trojan Detection".

## Authors

Mudar M. Almiani, Bandi Vamsi, and Ali Al Bataineh.

## What the package does

- The census counts exact and near-duplicate feature rows and describes the
  label and family structure (`src/audit/census.py`); majority-class floors
  come from `src/eval/floors.py`. For each threshold it also reports the size
  and label distribution of the similarity groups and splits the within-group
  pairs into direct near duplicates, pairs joined only through a chain of near
  duplicates, and pairs joined only by a shared design identifier
  (`results/census/group_structure.csv`). `results/census/free_row_groups.csv`
  gives the group of every Trojan-free row and how many infected variants of
  its family the group holds.
- The family checks record what the releases allow one to verify about the
  name-derived base-circuit families: identifier form, agreement of the label
  with the Trojan suffix, nearest-neighbour agreement in feature space, and
  matches with the Trust-Hub chip-level catalogue (`src/audit/family_checks.py`).
- The comparators carry hard leakage assertions (`src/run_cv.py`,
  `src/splits/protocols.py`).
  - P1 rows: stratified row-level folds.
  - PX exact duplicates: groups of identical feature rows joined with design
    identifiers.
  - P2 design identifiers: groups of rows sharing a design identifier.
  - P4 similarity groups: connected components of a thresholded
    cosine-similarity graph joined with design identifiers, at thresholds
    0.999 (key `P4_0p999`), 0.9995, and 0.9999, and as sensitivity analyses on
    log-transformed, rank-transformed, and raw features and on a
    Euclidean-distance graph with the same number of edges (`P4log_0p999`,
    `P4rank_0p999`, `P4raw_0p999`, `P4euc_0p999`).
  - P3 family holdout: each of the 10 HERO families with at least 19 rows is
    held out in turn.
- The common-population evaluation uses repeated K-fold cross-validation with
  pooled out-of-fold predictions, group-level bootstrap intervals, and fixed
  and validation-selected decision thresholds (`src/analysis/cv_analysis.py`).
  The number of independent units behind each interval and the outcome of
  family holdout for every held-out family are written by
  `src/analysis/evaluation_units.py`.
- The released-pipeline replication re-implements the detector pipeline
  distributed with the HERO data (deviations in
  `results/published/deviations.json`) and evaluates it as released and with
  duplication, shuffling, the correlation filter, and scaling applied in the
  released order to training rows only (`src/published/kalais_case_study.py`).
  The released code sets no seed for its multilayer perceptron, so the
  re-implemented model is also run with 20 initialization seeds
  (`results/published/mlp_seed_spread.csv`).
  `src/analysis/released_pipeline_analysis.py` adds what the released
  duplication loop copies, the test rows that coincide with a training row,
  and group-bootstrap intervals for the corrected scores
  (`results/published/duplication_facts.json`, `corrected_intervals.csv`). In
  `corrected_predictions.parquet` the column `sample_id` numbers the 906
  complete rows from zero; the analysis maps it back to the row numbers of the
  full table.
- The fixed-test removal diagnostic removes training rows that are near
  neighbours of a frozen test set and compares the result with random removals
  matched by class or by family and class, over 20 frozen splits
  (`src/run_p4_dedup.py`). Its summaries include the overlap of the removed
  rows, the remaining exposure of the test rows, and the smallest difference
  each contrast can detect (`results/extension_summary/`).
- The independent RISC-V and Web3 release is described by name-independent
  lexical counts of its 319 Verilog modules and analysed with the same models
  and pooled analysis, with module families as resampling units
  (`src/independent/run_rtl.py`). Its `siblings` step
  (`python src/independent/run_rtl.py --stage siblings`) adds class-wise recall
  and, for every test module, the same-family modules of either label in its
  training pool.
- Further analysis stages read the pooled predictions and write the residual
  contamination of every comparator (`src/analysis/comparator_contamination.py`),
  the predictions for duplicated and other Trojan-free rows
  (`src/analysis/row_mechanism.py`), the ranking within families
  (`src/analysis/within_family.py`), and the PT1721 summaries
  (`src/analysis/graph_cv_analysis.py`).
- The single-split design (five seeds; summaries in `results/summary/` and
  `results/extension_summary/`) runs P1 to P3 in `src/run.py` and P4 in
  `src/run_p4_dedup.py`; the repeated PT1721 graph experiments are in
  `src/run_graph_cv.py`.

## Auditing your own table

`examples/audit_table.py` applies the census, the similarity grouping, and the
leakage assertion to any table with one design per row.

```powershell
python examples/audit_table.py my_table.csv --label label --id design_id --out my_groups.csv
```

The table needs numeric feature columns and a label column with two classes;
the identifier column is optional. The script prints the numbers of exact and
near duplicates, the number and size of the similarity groups, and the share
of test rows that keep a near-duplicate training row under stratified random
folds and under group folds. It stops with an error if a pair at or above the
similarity level crosses a group fold, and it writes the group and the fold of
every row to the output file. The table stays on your machine. The level
(`--tau`, default 0.999), the number of folds, and the seed are options;
`python examples/audit_table.py --help` lists them.

## Requirements

Python 3.12 and about 2 GB of free memory. All computation runs on a CPU; no
GPU is used. The results were produced and the instructions below were tested
on Windows 11 only; macOS and Linux are expected to work but were not tested.
`requirements.txt` pins
the 13 direct dependencies, and `requirements-lock.txt` lists the complete
environment in which the reported results were produced (54 distributions,
Python 3.12 on Windows 11); install from either file.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, keep the path of the virtual environment short, for example
`py -3.12 -m venv C:\venvs\htleak`, or enable long paths in Windows. The PyTorch
wheel contains files whose full path otherwise exceeds the 260-character limit,
and pip then stops with `WinError 206`.

macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduction

The fast path regenerates every figure, results table, and reported number from
the result files shipped in this repository, without any download and in about
one minute, and compares their SHA-256 digests with the shipped list
(`results/paper/OUTPUT_SHA256.json`). Tables and numbers are written with
fixed line endings, so their digests do not depend on the operating system.
Figure files embed fonts, and their digests are expected to match only in the
tested environment (Windows 11 with the pinned packages); elsewhere a changed
figure digest does not indicate a changed result.

```powershell
python reproduce.py --fast
```

Full path, from the public sources (downloads about 6 MB, then runs every
experiment; about two hours on a laptop CPU). Move the shipped results aside
first; the full path refuses to start while `results/` holds files, because its
resumable stages would otherwise reuse them. Then compare the two:

```powershell
Move-Item results results_shipped
python reproduce.py --full
python reproduce.py --compare results_shipped
```

The full path downloads the five archives of the three releases (two
commit-pinned GitHub archives at the start and the three Zenodo archives of the
RISC-V and Web3 release in the `independent_release` stage), verifies their
SHA-256 checksums, extracts them, runs the tests and every experiment and
analysis, and regenerates figures, tables, and numbers. Thread counts that change
floating-point summation (XGBoost, the random forest, and the tabular MLP) are
fixed in `configs/base.yaml`, the replication of the released pipeline runs
XGBoost with one thread, and `reproduce.py` limits the numerical libraries of
every stage to 12 threads. `src/paper/make_tables.py` asserts the properties
that the article states in words (for example which contrasts are
significant); if a rerun on another platform changes one of them, table
generation stops and names the property. `--compare` compares every CSV, JSON, and
Parquet file of the reference copy with the regenerated one and lists each file
that is missing, whose shape or columns differ, whose numeric values differ by
more than 1e-9, or whose other values differ, naming the first differing column
of each table and up to three differing fields of each JSON file. Timing
fields, run identifiers and generation times, the recorded hyperparameter
choice, and the hash files `trace_index.csv`, `trace.json`, and
`OUTPUT_SHA256.json` are not compared. Other processors or library builds may produce last-digit
differences that it will list.

Individual stages run with `python reproduce.py --stage NAME`; the stage names
and their order are listed in `reproduce.py`.
The tests in `tests/` read the raw releases, so run them after the `acquire`
and `extract` stages or as part of the full path.

### What is reproduced

Every number, table, and figure of the article is produced by this code in the
pinned environment; `results/paper/number_register.csv` names, for each
reported number, the generating function in `src/paper/` and the result files
which that function reads. The replication of the
detector pipeline released with the HERO data is a re-implementation of that
pipeline in current library versions and not a run of its 2020 environment.
Five of its seven classifiers reproduce the published accuracies at their
printed precision and XGBoost differs by one test row. The multilayer
perceptron, re-implemented in PyTorch, does not reproduce the published value
for any of 20 initialization seeds. The counts of identical training and test
rows in that pipeline follow from its preprocessing and split alone and do not
depend on a classifier. The seven deviations from the released code are listed
in `results/published/deviations.json`.

## Data

The raw data are not part of this repository.

| Release | Source | Licence | Pinned version |
|---|---|---|---|
| HERO table | https://github.com/Kkalais/Hardware-Trojan-Detection | MIT (K. Kalais, 2020) | commit 1384bb113bf4a468ab51ef06e94b47636e33d19e |
| PT1721 graphs | https://github.com/PT1721/Hardware-Trojan-Detection | none stated | commit 85e07d6dd7f50cf16d0cafc78f5f255ce78484c9 |
| RISC-V and Web3 modules | https://doi.org/10.5281/zenodo.11035341 | CC BY 4.0 | Zenodo version 1.0 |

`src/data/acquire.py` and `src/independent/run_rtl.py` download the archives and
refuse any file whose SHA-256 differs from the value pinned in
`configs/base.yaml`; `data/raw/CHECKSUMS.txt` lists the same values. The
repository ships derived, row-indexed manifests (labels, design identifiers,
families, group maps, and split indices), dataset profiles, pooled predictions,
and summaries, but no feature values, graphs, or source files of the releases.
`data/manifests/trusthub_chip_level_catalogue.csv` holds the names of the 106
entries of the Trust-Hub chip-level benchmark list
(https://trust-hub.org/#/benchmarks/chip-level-trojan, read on 1 December 2026),
used only to check which HERO identifiers are catalogued benchmarks.

## Results

The table below is generated by `src/paper/make_tables.py` from
`results/cv_summary/pooled_metrics.csv`.

<!-- RESULTS:START -->
HERO, repeated 5-fold cross-validation (P3: one fold per held-out family) with pooled out-of-fold predictions (5 repetitions), fixed threshold 0.5. Intervals resample the similarity groups at tau = 0.999 (43 groups; 35 on the P3 rows). Columns: macro-F1 averages the F1 scores of both classes; ROC-AUC treats Trojan-infected as positive; Trojan-free recall is the percentage of the 21 Trojan-free rows (14 for P3) predicted Trojan-free. The all-infected classifier scores macro-F1 0.494 on 907 rows and 0.496 on the 877 rows of the held-out families.

| Comparator | Population | Model | macro-F1 [95% CI] | ROC-AUC [95% CI] | Trojan-free recall (%) |
|---|---|---|---|---|---|
| P1 rows | 907 rows | LR | 0.508 [0.454, 0.533] | 0.463 [0.303, 0.574] | 21.9 |
| P1 rows | 907 rows | RF | 0.595 [0.502, 0.685] | 0.824 [0.736, 0.889] | 17.1 |
| P1 rows | 907 rows | XGBoost | 0.534 [0.485, 0.605] | 0.635 [0.498, 0.724] | 29.5 |
| P1 rows | 907 rows | MLP | 0.518 [0.478, 0.571] | 0.464 [0.349, 0.582] | 14.3 |
| PX exact duplicates | 907 rows | LR | 0.527 [0.464, 0.608] | 0.536 [0.363, 0.679] | 31.4 |
| PX exact duplicates | 907 rows | RF | 0.507 [0.488, 0.534] | 0.762 [0.637, 0.869] | 2.9 |
| PX exact duplicates | 907 rows | XGBoost | 0.510 [0.455, 0.589] | 0.530 [0.346, 0.684] | 20.0 |
| PX exact duplicates | 907 rows | MLP | 0.501 [0.464, 0.537] | 0.450 [0.360, 0.538] | 11.4 |
| P2 design identifiers | 907 rows | LR | 0.521 [0.459, 0.603] | 0.504 [0.323, 0.657] | 29.5 |
| P2 design identifiers | 907 rows | RF | 0.504 [0.489, 0.519] | 0.797 [0.677, 0.906] | 1.9 |
| P2 design identifiers | 907 rows | XGBoost | 0.508 [0.458, 0.589] | 0.509 [0.332, 0.671] | 17.1 |
| P2 design identifiers | 907 rows | MLP | 0.508 [0.473, 0.563] | 0.462 [0.369, 0.543] | 8.6 |
| P4, tau = 0.9999 | 907 rows | LR | 0.494 [0.439, 0.539] | 0.514 [0.333, 0.648] | 26.7 |
| P4, tau = 0.9999 | 907 rows | RF | 0.506 [0.475, 0.557] | 0.742 [0.608, 0.854] | 8.6 |
| P4, tau = 0.9999 | 907 rows | XGBoost | 0.481 [0.414, 0.544] | 0.506 [0.341, 0.653] | 25.7 |
| P4, tau = 0.9999 | 907 rows | MLP | 0.507 [0.459, 0.583] | 0.495 [0.356, 0.603] | 13.3 |
| P4, tau = 0.9995 | 907 rows | LR | 0.491 [0.432, 0.563] | 0.508 [0.350, 0.649] | 30.5 |
| P4, tau = 0.9995 | 907 rows | RF | 0.476 [0.413, 0.560] | 0.660 [0.497, 0.810] | 6.7 |
| P4, tau = 0.9995 | 907 rows | XGBoost | 0.373 [0.299, 0.445] | 0.464 [0.308, 0.622] | 37.1 |
| P4, tau = 0.9995 | 907 rows | MLP | 0.486 [0.455, 0.535] | 0.450 [0.347, 0.551] | 19.0 |
| P4, tau = 0.999 | 907 rows | LR | 0.478 [0.379, 0.608] | 0.458 [0.296, 0.655] | 19.0 |
| P4, tau = 0.999 | 907 rows | RF | 0.412 [0.315, 0.507] | 0.426 [0.248, 0.647] | 2.9 |
| P4, tau = 0.999 | 907 rows | XGBoost | 0.397 [0.295, 0.506] | 0.466 [0.303, 0.607] | 33.3 |
| P4, tau = 0.999 | 907 rows | MLP | 0.460 [0.411, 0.509] | 0.518 [0.374, 0.631] | 31.4 |
| P3 family holdout | 877 rows | LR | 0.502 [0.454, 0.523] | 0.565 [0.339, 0.733] | 15.7 |
| P3 family holdout | 877 rows | RF | 0.450 [0.345, 0.551] | 0.530 [0.280, 0.753] | 24.3 |
| P3 family holdout | 877 rows | XGBoost | 0.403 [0.253, 0.486] | 0.506 [0.267, 0.704] | 35.7 |
| P3 family holdout | 877 rows | MLP | 0.494 [0.452, 0.503] | 0.502 [0.382, 0.606] | 12.9 |
| P4 on log features, tau = 0.999 | 907 rows | LR | 0.383 [0.275, 0.472] | 0.375 [0.256, 0.492] | 27.6 |
| P4 on log features, tau = 0.999 | 907 rows | RF | 0.359 [0.240, 0.452] | 0.428 [0.175, 0.672] | 11.4 |
| P4 on log features, tau = 0.999 | 907 rows | XGBoost | 0.318 [0.206, 0.411] | 0.390 [0.237, 0.563] | 38.1 |
| P4 on log features, tau = 0.999 | 907 rows | MLP | 0.463 [0.403, 0.532] | 0.461 [0.332, 0.591] | 18.1 |
| P4 on rank features, tau = 0.999 | 907 rows | LR | 0.467 [0.404, 0.535] | 0.428 [0.323, 0.533] | 15.2 |
| P4 on rank features, tau = 0.999 | 907 rows | RF | 0.439 [0.347, 0.518] | 0.650 [0.397, 0.847] | 4.8 |
| P4 on rank features, tau = 0.999 | 907 rows | XGBoost | 0.430 [0.311, 0.533] | 0.487 [0.296, 0.669] | 31.4 |
| P4 on rank features, tau = 0.999 | 907 rows | MLP | 0.499 [0.460, 0.555] | 0.447 [0.336, 0.548] | 12.4 |
| P4 on raw features, tau = 0.999 | 907 rows | LR | 0.357 [0.214, 0.487] | 0.446 [0.257, 0.607] | 32.4 |
| P4 on raw features, tau = 0.999 | 907 rows | RF | 0.477 [0.395, 0.616] | 0.596 [0.377, 0.789] | 9.5 |
| P4 on raw features, tau = 0.999 | 907 rows | XGBoost | 0.308 [0.159, 0.438] | 0.496 [0.342, 0.678] | 61.0 |
| P4 on raw features, tau = 0.999 | 907 rows | MLP | 0.485 [0.409, 0.566] | 0.491 [0.368, 0.595] | 33.3 |
| P4 on Euclidean distance, matched edge count | 907 rows | LR | 0.501 [0.442, 0.561] | 0.497 [0.320, 0.643] | 26.7 |
| P4 on Euclidean distance, matched edge count | 907 rows | RF | 0.305 [0.205, 0.408] | 0.306 [0.149, 0.520] | 7.6 |
| P4 on Euclidean distance, matched edge count | 907 rows | XGBoost | 0.270 [0.173, 0.331] | 0.308 [0.182, 0.460] | 35.2 |
| P4 on Euclidean distance, matched edge count | 907 rows | MLP | 0.505 [0.444, 0.571] | 0.531 [0.411, 0.652] | 26.7 |
<!-- RESULTS:END -->

## Repository layout

| Path | Contents |
|---|---|
| `configs/base.yaml` | seeds, comparators, thresholds, model grids, source archives |
| `src/data/` | checksum-verified acquisition, loaders, dataset profiles |
| `src/audit/` | census, similarity groups and their structure, family checks, comparators, removal diagnostic |
| `src/splits/` | single-split protocols P1 to P4 |
| `src/models/` | tabular and graph models |
| `src/eval/` | metrics, floors, intervals, rankings |
| `src/analysis/` | pooled out-of-fold analysis, contamination, row mechanism, independent units, family-holdout outcomes, intervals for the released pipeline |
| `src/published/` | replication of the released HERO detector pipeline |
| `src/independent/` | features and analysis of the RISC-V and Web3 release |
| `src/similarity/`, `src/utils/` | design-similarity helpers, seeding and thread control |
| `src/run.py`, `src/run_p4_dedup.py`, `src/run_cv.py`, `src/run_graph_cv.py`, `src/aggregate.py` | experiment runners and the single-split summary |
| `src/viz/`, `src/paper/` | figure, table, and number generation |
| `examples/` | audit of a user-supplied table |
| `data/manifests/` | group maps and split manifests (row indices only), Trust-Hub benchmark names |
| `requirements.txt`, `requirements-lock.txt` | direct pins and the complete environment |
| `CITATION.cff` | citation metadata of this release |
| `results/` | shipped result summaries and pooled predictions |
| `results/paper/` | article tables, the PT1721 table by model (`tables/graph.tex`), additional detail tables (`detail_*.tex`), and every reported number (`numbers.json`) |
| `figures/` | the article figure (`fig_comparators.pdf`), an overview of the study design (`fig_study.pdf`), and additional detail figures (`fig_detail_*.pdf`), regenerated from `results/` |
| `tests/` | leakage, determinism, and metric checks |

## Citation

Citation metadata are in `CITATION.cff` (version 1.1.0 of the code and
results). Please cite the article named above.

## Licence

The code is released under the MIT licence (`LICENSE`). Third-party notices
are in `THIRD_PARTY_NOTICES.md`. The licence of this repository does not
extend to the upstream datasets.
