#!/usr/bin/env python3
"""Check that every reference answer in eval/testset.json is backed by the corpus.

Each question names a product, one or more SDS sections, and an exact evidence
phrase. This prints a table of hits and exits non-zero if any phrase is missing,
so an invented reference cannot quietly enter the evaluation set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.data_loader import get_documents  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    testset = json.loads((ROOT / "eval" / "testset.json").read_text())
    docs = get_documents()
    index = {}
    for doc in docs:
        index[(doc.metadata["product_name"], doc.metadata["section_number"])] = doc.page_content

    failures = 0
    for item in testset["questions"]:
        evidence = item["evidence"]
        hit_sections = [
            s
            for s in item["sections"]
            if evidence.lower() in index.get((item["product"], s), "").lower()
        ]
        status = "OK " if hit_sections else "MISS"
        if not hit_sections:
            failures += 1
        print(f"{status} {item['id']} {item['product'][:38]:38s} sections={item['sections']} evidence={evidence!r}")

    print(f"\n{len(testset['questions']) - failures}/{len(testset['questions'])} references verified against the corpus")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
