# SDTC Fast11: targeted performance update

Base: Askly_SDTC_AST_ADT_Fast10.zip. No new pretrained models or linguistic
replacement rules. Existing APIs, canonical AST/ADT codec, MiniLM and
DeBERTa validation and full profile remain intact.

Changes:
- Fast Tesseract receives an uncompressed lossless PGM raster instead of PNG.
- PDF OCR consumes raster pixels directly, avoiding round-trip PNG encode/decode.
- Identical rendered scan pages share one OCR future, retaining original page
  order, image references, confidence checks and transcripts at every position.
- Native PDF image bytes extracted during conversion are reused during asset collection.
- Fast vector preview PNGs use a cheaper lossless encoding; their pixels remain
  identical. The original document and native media bytes remain authoritative.
- Benchmark includes actual OCR calls, OCR cache hits and exact phrase eligible
  AST spans, including OCR quotations. Neural eligible AST prose remains a
  separate metric. A zero neural count for an OCR-only document is expected:
  unverified OCR quotes may participate in reversible exact phrase factoring
  but are not silently turned into semantically rewritten native text.
- Existing neural batching and thresholds are retained; no model verification
  bypass was introduced. No claim that OCR confidence establishes semantic truth.

Verification in the development environment:
- 156 tests passed (including three new Fast11 regression tests).
- Real Tesseract 5.5.0 sample, 12 identical scanned pages, 4 OCR workers;
  Fast10: 3.948s total, 12 OCR calls, 12 transcripts, canonical verified.
  Fast11: 1.582s total, 1 OCR call, 11 cache hits, 12 transcripts,
  canonical verified. Outputs' canonical Markdown matched byte for byte.
  This is one synthetic duplicate-page test, not a claim about unique pages
  or the user's three benchmark files. The timing includes service compression
  and summary; both used separate fresh processes.
- Real MiniLM/DeBERTa checkpoints are not installed in this environment.
  Neural unit tests use test doubles; the Kaggle benchmark runs the real
  checkpoint smoke test and reports availability. No real model speed
  or end-to-end 10-second guarantee is claimed.

Use KAGGLE_FAST11_RUN.md for a fresh run; retain all original inputs and
enable OCR and the neural dependencies. Ensure results include actual completed
time, canonical roundtrip and real model smoke status. Compare with Fast10
using identical hardware, documents, tokenizer and worker count.
