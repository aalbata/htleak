"""Download two commit-pinned GitHub source archives and verify SHA-256.
The IEEE DataPort copy of HERO requires sign-in and is not used.
Idempotent: skips files already present with matching checksum."""
import hashlib
import pathlib
import sys
import urllib.request

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    raw = ROOT / cfg["data"]["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    for src in cfg["data"]["sources"]:
        dest = raw / f"{src['name']}.tar.gz"
        expected = src["sha256"].lower()
        if dest.exists():
            actual = sha256(dest)
            if actual != expected:
                raise SystemExit(
                    f"checksum mismatch for existing {dest.name}: "
                    f"expected {expected}, got {actual}; remove the file and retry"
                )
        else:
            print(f"downloading {src['url']}")
            partial = dest.with_suffix(dest.suffix + ".part")
            try:
                urllib.request.urlretrieve(src["url"], partial)
                actual = sha256(partial)
                if actual != expected:
                    raise SystemExit(
                        f"checksum mismatch for downloaded {dest.name}: "
                        f"expected {expected}, got {actual}"
                    )
                partial.replace(dest)
            finally:
                partial.unlink(missing_ok=True)
        print(f"{dest.name}: verified {expected}")


if __name__ == "__main__":
    sys.exit(main())
