#!/usr/bin/env python3
"""Download the safety data sheet (SDS) corpus used by the pipeline.

The corpus is not stored in this repository (see .gitignore: data/). This script
re-downloads it from the manufacturer's public document server and writes a
manifest with the URL and SHA-256 of every file, so a clone can rebuild exactly
the corpus the published results were measured on.

Usage:
    python scripts/fetch_corpus.py            # download + write manifest
    python scripts/fetch_corpus.py --verify   # re-check existing files against manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MANIFEST = ROOT / "scripts" / "corpus_manifest.json"

BASE = "https://th.dow.com/content/dam/corp/documents/sgc-styron/"

# English (region 01) SDS for ten STYRON polystyrene grades. Public documents.
DOCUMENTS = [
    ("921-00001-01-gpps-styron-656d-clear-polystyrene-msds.pdf", "STYRON 656D"),
    ("921-00002-01-gpps-styron-685d-clear-polystyrene-msds.pdf", "STYRON 685D"),
    ("921-00003-01-gpps-xq-82323-00-msds.pdf", "STYRON XQ-82323.00"),
    ("921-00007-01-hips-styron-438-natural-polystyrene-msds.pdf", "STYRON 438"),
    ("921-00008-01-hips-styron-486m-natural-polystyrene-msds.pdf", "STYRON 486M"),
    ("921-00009-01-hips-styron-a-tech-1180-natural-polystyrene-msds.pdf", "STYRON A-TECH 1180"),
    ("921-00010-01-hips-styron-a-tech-1175-natural-polystyrene-msds.pdf", "STYRON A-TECH 1175"),
    ("921-00011-01-hips-xq-83180-msds.pdf", "STYRON XQ-83180"),
    ("921-00017-01-irps-styron-6300-ignition-resistant-polystyrene-natural-msds.pdf", "STYRON 6300"),
    ("921-00018-01-irps-xq-81900-00-experimental-ignition-resistant-polystyrene-black-msds.pdf", "STYRON XQ-81900.00"),
]

HEADERS = {"User-Agent": "rag-in-production/1.0 (corpus fetch; contact: repo owner)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(filename: str) -> Path:
    url = BASE + filename
    dest = DATA_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise RuntimeError(f"{filename}: server did not return a PDF")
    dest.write_bytes(resp.content)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="verify existing files against the manifest")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)

    if args.verify:
        manifest = json.loads(MANIFEST.read_text())
        bad = []
        for entry in manifest["documents"]:
            path = DATA_DIR / entry["filename"]
            if not path.exists():
                bad.append(f"missing: {entry['filename']}")
            elif sha256(path) != entry["sha256"]:
                bad.append(f"checksum mismatch: {entry['filename']}")
        print("\n".join(bad) if bad else f"OK: {len(manifest['documents'])} documents match the manifest")
        return 1 if bad else 0

    entries = []
    for filename, product in DOCUMENTS:
        path = download(filename)
        entries.append(
            {
                "filename": filename,
                "product": product,
                "url": BASE + filename,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
        print(f"  {path.stat().st_size:>8,} B  {product}")
        time.sleep(0.5)

    manifest = {
        "source": "th.dow.com (The Dow Chemical Company public document server)",
        "note": "Ten STYRON polystyrene safety data sheets, English edition. Downloaded by scripts/fetch_corpus.py.",
        "documents": entries,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n{len(entries)} documents -> {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
