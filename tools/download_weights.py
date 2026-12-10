#!/usr/bin/env python
# Download released checkpoints from a GitHub Release (placeholder).
# Set RELEASE_URL to the repository release URL, then:
#   python tools/download_weights.py --out data/weights
# Checkpoint filenames and SHA-256 are recorded in the release manifest;
# this script does not load or deserialize any downloaded checkpoint.
import argparse
import hashlib
import json
from pathlib import Path

RELEASE_URL = ""  # e.g. https://github.com/<owner>/<repo>/releases/tag/<tag>


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Download release checkpoints")
    ap.add_argument("--out", default="data/weights")
    ap.add_argument("--manifest", help="optional release manifest JSON: file -> sha256")
    args = ap.parse_args()
    if not RELEASE_URL:
        raise SystemExit("RELEASE_URL is not configured; see the README checkpoint section.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Release: {RELEASE_URL}")
    if args.manifest:
        records = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        for name, expected in records.items():
            target = out / name
            if target.exists() and sha256(target) == expected:
                print(f"cached  {name}")
            else:
                print(f"missing {name} (expected sha256 {expected})")
    else:
        print("No manifest provided; download artifacts from the release page manually.")


if __name__ == "__main__":
    main()
