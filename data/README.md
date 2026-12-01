# Data acquisition and derived artifacts

Third-party raw data are not redistributed. Three sources are downloaded at
run time and checked against the SHA-256 values pinned in `configs/base.yaml`
(also listed in `raw/CHECKSUMS.txt`):

- the HERO table, from the Kkalais/Hardware-Trojan-Detection repository at a
  pinned commit (`src/data/acquire.py`);
- the PT1721 graphs, from the PT1721/Hardware-Trojan-Detection repository at a
  pinned commit (`src/data/acquire.py`);
- the RISC-V and Web3 Verilog modules, from Zenodo record 11035341
  (`src/independent/run_rtl.py`).

`interim/` holds dataset profiles (row counts, class balance, column names, and
the subset check of the smaller HERO spreadsheets). `manifests/` holds the
family map, the cleaning manifest with similarity-component and group labels,
and every split manifest of the single-split design. These files identify
source rows by index, identifier, label, and feature-row hash; they contain no
feature values or graphs.
