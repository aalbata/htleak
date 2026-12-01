# Third-party notices

## HERO / CASlab table and detector pipeline

Source: https://github.com/Kkalais/Hardware-Trojan-Detection, commit
1384bb113bf4a468ab51ef06e94b47636e33d19e. The data file `Data/HEROdata2.xlsx`
is downloaded at run time and is not included in this repository. The
row-indexed manifests in `data/manifests/` (labels, circuit identifiers,
families, group maps, split indices) are derived from it, and
`src/published/kalais_case_study.py` re-implements the preprocessing order of
its `preprocess_data.py` and the classifier settings of its `main.py`. The
upstream licence is reproduced below.

```
MIT License

Copyright (c) 2020 Konstantinos Kalais

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## PT1721 graphs

Source: https://github.com/PT1721/Hardware-Trojan-Detection, commit
85e07d6dd7f50cf16d0cafc78f5f255ce78484c9. The repository states no licence.
Its files are downloaded at run time for local analysis and are not
redistributed here; only row indices and design names appear in the split
manifests.

## Trust-Hub benchmark names

`data/manifests/trusthub_chip_level_catalogue.csv` lists the names of the 106
entries of the chip-level Trojan benchmark list published by Trust-Hub at
https://trust-hub.org/#/benchmarks/chip-level-trojan, as read on 1 December
2026. Only the names are included; no benchmark file is redistributed. Trust-Hub
asks users of its benchmarks to cite H. Salmani, M. Tehranipoor, and R. Karri,
"On design vulnerability analysis and trust benchmarks development," ICCD 2013,
and B. Shakya et al., "Benchmarking of hardware Trojans and maliciously affected
circuits," Journal of Hardware and Systems Security, 2017.

## Software dependencies

The Python packages listed in `requirements.txt` are installed from the
Python Package Index under their own licences and are not redistributed.

## RISC-V and Web3 modules

Source: V. T. Hayashi, "Hardware Trojan dataset of RISC-V and Web3", Zenodo,
version 1.0, https://doi.org/10.5281/zenodo.11035341, licensed under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0); described in
V. T. Hayashi and W. V. Ruggiero, Data, vol. 9, no. 6, Art. no. 82, 2024. The
archives are downloaded at run time, checked against their SHA-256 values, and
not redistributed. `results/independent/manifest.csv` lists the module file
names, labels, and SHA-256 values, and the other files in `results/independent/`
are derived from name-independent lexical counts computed after removing
comments; no source text of the release is included.
