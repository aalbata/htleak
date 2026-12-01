"""Check regenerated outputs against the shipped SHA-256 manifest.

  python src/paper/check_release.py --outputs   compare figures, tables, numbers
  python src/paper/check_release.py --write     write results/paper/OUTPUT_SHA256.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/paper/OUTPUT_SHA256.json"


def outputs():
    files = sorted((ROOT / "figures").glob("*.pdf"))
    files += sorted((ROOT / "results/paper/tables").glob("*.tex"))
    files.append(ROOT / "results/paper/numbers.json")
    return files


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--outputs", action="store_true")
    g.add_argument("--write", action="store_true")
    args = ap.parse_args()
    current = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in outputs()}
    if args.write:
        MANIFEST.write_text(json.dumps(current, indent=1, sort_keys=True), encoding="utf-8",
                            newline="\n")
        print(f"wrote {len(current)} output digests")
        return
    shipped = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = sorted(set(shipped) - set(current))
    extra = sorted(set(current) - set(shipped))
    changed = sorted(k for k in set(shipped) & set(current) if shipped[k] != current[k])
    print(f"{len(shipped)} shipped outputs; {len(changed)} changed, "
          f"{len(missing)} missing, {len(extra)} new")
    for k in changed + missing + extra:
        print("  ", k)
    if changed or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
