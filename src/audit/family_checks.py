"""Checks of the name-derived base-circuit families of the HERO and PT1721
releases.

Families are obtained from design identifiers by removing the Trojan suffix
(`_t` followed by digits). No netlist accompanies the HERO table, so the
assignment cannot be recomputed from circuit structure. This module records
what can be checked from the releases:

  naming        every identifier is a host name or a host name plus suffix,
                and the label follows the suffix
  neighbours    how often the nearest other HERO row in the audit
                representation belongs to the same family
  catalogue     which HERO identifiers appear, under the same host name, in
                the list of Trust-Hub chip-level benchmarks
                (data/manifests/trusthub_chip_level_catalogue.csv)
  groups        the similarity groups that contain rows of two or more families

Outputs: results/census/family_checks.json and
results/census/family_nearest_neighbour.csv (one row per family).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audit.clustering import frozen_audit_representation, similarity_matrix  # noqa: E402
from src.audit.groups import p4_groups  # noqa: E402
from src.data.load import CANON, family_of, load_hero, load_pt1721  # noqa: E402

VARIANT = re.compile(r"^(?P<host>.+)_t\d+$")


def naming(design_id, y):
    """Counts of host identifiers, variant identifiers, and identifiers of
    neither form, and the agreement between the suffix and the label."""
    design_id = np.asarray(design_id)
    y = np.asarray(y)
    is_variant = np.array([bool(VARIANT.match(d)) for d in design_id])
    hosts = {d for d in design_id[~is_variant]}
    variant_hosts = {VARIANT.match(d).group("host") for d in design_id[is_variant]}
    return {
        "n_rows": int(len(design_id)),
        "n_identifiers": int(len(set(design_id.tolist()))),
        "rows_with_host_identifier": int((~is_variant).sum()),
        "rows_with_variant_identifier": int(is_variant.sum()),
        "host_identifier_rows_trojan_free": int(((~is_variant) & (y == 0)).sum()),
        "variant_identifier_rows_infected": int((is_variant & (y == 1)).sum()),
        "label_follows_suffix": bool(((~is_variant) == (y == 0)).all()),
        "n_families": int(len(hosts | variant_hosts)),
        "families_with_host_row": int(len(hosts)),
        "families_without_host_row": sorted(variant_hosts - hosts),
    }


def nearest_neighbour_agreement(S, family, y):
    """For every row, whether its nearest other row lies in the same family."""
    family = np.asarray(family)
    off = S.copy()
    np.fill_diagonal(off, -np.inf)
    nn = off.argmax(axis=1)
    same = family[nn] == family
    per_family = (pd.DataFrame({"family": family, "same": same, "free": np.asarray(y) == 0})
                  .groupby("family")
                  .agg(n_rows=("same", "size"), n_trojan_free=("free", "sum"),
                       nearest_in_same_family=("same", "sum"))
                  .reset_index())
    per_family["share"] = per_family.nearest_in_same_family / per_family.n_rows
    other = [{"row": int(i), "family": family[i], "nearest_row": int(nn[i]),
              "nearest_family": family[nn[i]], "similarity": float(off[i, nn[i]])}
             for i in np.where(~same)[0]]
    return per_family, {"rows_with_nearest_in_same_family": int(same.sum()),
                        "n_rows": int(len(same)),
                        "share": float(same.mean()),
                        "rows_with_nearest_in_other_family": other}


def catalogue_match(design_id, catalogue_path):
    """HERO variant identifiers that equal a catalogued benchmark name."""
    names = pd.read_csv(catalogue_path, comment="#").name
    catalogue = {CANON(n) for n in names}
    catalogued_hosts = {family_of(c) for c in catalogue if VARIANT.match(c)}
    variants = sorted({d for d in design_id if VARIANT.match(d)})
    in_host = [d for d in variants if family_of(d) in catalogued_hosts]
    matched = [d for d in in_host if d in catalogue]
    by_host = {}
    for d in matched:
        by_host[family_of(d)] = by_host.get(family_of(d), 0) + 1
    return {
        "catalogue_entries": int(len(names)),
        "variant_identifiers": int(len(variants)),
        "variant_identifiers_matching_catalogue": int(len(matched)),
        "matches_by_host": dict(sorted(by_host.items())),
        "families_with_a_match": int(len(by_host)),
        "variant_identifiers_of_catalogued_hosts_without_match":
            sorted(set(in_host) - set(matched)),
        "variant_identifiers_of_other_hosts": int(len(variants) - len(in_host)),
        "other_hosts": sorted({family_of(d) for d in variants} - catalogued_hosts),
    }


def spanning_groups(groups, family):
    out = []
    for g in np.unique(groups):
        fams = pd.Series(np.asarray(family)[groups == g]).value_counts()
        if len(fams) > 1:
            out.append({"group": int(g), "rows": int(fams.sum()),
                        "families": {k: int(v) for k, v in fams.items()}})
    return sorted(out, key=lambda r: -r["rows"])


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    out = ROOT / "results/census"
    out.mkdir(parents=True, exist_ok=True)
    hero = load_hero(ROOT / cfg["data"]["extracted"]["hero"])
    Xs, _ = frozen_audit_representation(hero["X"])
    S = similarity_matrix(Xs)
    per_family, nn = nearest_neighbour_agreement(S, hero["family"], hero["y"])
    per_family.to_csv(out / "family_nearest_neighbour.csv", index=False)
    primary = float(cfg["splits"]["p4_primary_threshold"])
    groups = p4_groups(S, primary, hero["design_id"])
    report = {
        "hero": {
            "naming": naming(hero["design_id"], hero["y"]),
            "nearest_neighbour": nn,
            "catalogue": catalogue_match(
                hero["design_id"], ROOT / "data/manifests/trusthub_chip_level_catalogue.csv"),
            "groups_spanning_families": spanning_groups(groups, hero["family"]),
        },
    }
    for name in ("pt1721_ast", "pt1721_dfg"):
        ds = load_pt1721(ROOT / cfg["data"]["extracted"][name], name)
        report[name] = {"naming": naming(ds["design_id"], ds["y"])}
    with open(out / "family_checks.json", "w") as f:
        json.dump(report, f, indent=2)
    h = report["hero"]
    print(json.dumps({"naming": h["naming"],
                      "nearest_share": h["nearest_neighbour"]["share"],
                      "catalogue": {k: v for k, v in h["catalogue"].items()
                                    if k != "matches_by_host"},
                      "spanning": h["groups_spanning_families"],
                      "pt1721_ast": report["pt1721_ast"]["naming"]}, indent=1))


if __name__ == "__main__":
    main()
