# The corpus

Ten safety data sheets (SDS), English editions, for STYRON polystyrene grades:

| Products | Family |
| --- | --- |
| STYRON 656D, 685D, XQ-82323.00 | general purpose polystyrene |
| STYRON 438, 486M, A-TECH 1175, A-TECH 1180, XQ-83180 | high impact polystyrene |
| STYRON 6300, XQ-81900.00 | ignition resistant polystyrene |

They come from Dow's public document server (`th.dow.com`). `scripts/fetch_corpus.py`
downloads them and writes `scripts/corpus_manifest.json` with the URL, byte size and
SHA-256 of each file, so the exact corpus behind the published numbers can be rebuilt:

```bash
python scripts/fetch_corpus.py            # download + write the manifest
python scripts/fetch_corpus.py --verify   # check an existing corpus against it
```

`data/` is gitignored, as it was in the original repository, so the PDFs are not
committed. The manifest is.

## Why not the Covestro sheets the notebooks use

The notebooks read `data/80103425 EN US.pdf` and ask about BAYBLEND M750,
DESMOPHEN XP 2680 and BAYBOND PU 407. Those files were never committed, and Covestro's
SDS portal does not serve them to scripted or browser-driven requests: every
`/api/uwsi/download` request redirects to the SDS search page instead of a PDF, with
and without a session cookie, and the product pages redirect to a brand page. I tried
plain HTTP first and a real browser session second before switching sources.

Any GHS safety data sheet has the same sixteen sections, so the loader, the questions
and the pipeline are the same either way; only the products differ.

## Shape

- 10 documents, 16 sections each, 160 section documents
- 282 chunks at the shipped settings (chunk size 1000, overlap 200)
- 13 evaluation questions, every reference answer checked against the corpus by
  `scripts/verify_testset.py` (13/13)
