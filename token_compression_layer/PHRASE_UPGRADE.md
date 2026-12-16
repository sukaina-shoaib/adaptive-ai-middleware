# Askly SDTC — phrase-level AST/ADT and bounded transport

## Why the old 4.32% result was low

The previous measured benchmark saved 4,570 of 105,836 converted Markdown tokens.
It relied on whole-block factoring. Even two paragraphs with long identical
substrings were not reusable if the rest of each paragraph was different.
The new route mines repeated multiword phrases inside source-mapped AST nodes,
including ordinary headings, list items, plain table cells and OCR quotes.

### Actual model-ready pipeline

1. Document to Markdown (same conversion and OCR options as before).
2. CommonMark AST: keep text ranges, exact document order, syntax and asset links.
3. Map + ordered List: collect repeated literal phrases, rank by potential token
   gain, select nonoverlapping occurrences, construct a self-contained glossary.
4. Compare two readable reference formats: numbered labels and collision-free
   single-token uppercase labels, using dynamic initials where possible.
   All label definitions and expansion instructions are included in BPE cost.
5. Compare against previous exact block and MiniLM/DeBERTa-assisted routes.
   Also try layout normalization only when the parsed Markdown AST matches
   after normalizing soft line breaks. Choose the shortest complete route.
6. Verify every glossary expands exactly to its selected base. Original
   converted Markdown and original source stay available in canonical/full
   export. No code content is rewritten by default.
7. Report exact cl100k_base text tokens, actual routed text, phrase groups,
   occurrences, net saved tokens, roundtrip, and conversion/asset/codec timings.

MiniLM remains the candidate similarity model and DeBERTa the bidirectional
entailment validator. No new model or training dependency is added. Neural
semantic equivalence and downstream model comprehension are NOT proven by
these tests. Canonical mode is available for strict tasks or any model that
fails to interpret the self-contained glossary. The previous 4.32% refers
to text tokens only; image/vision token charges are never included.

## Performance changes

The old reversible codec compared the full BPE encoding of up to hundreds of
candidates every iteration. The new version ranks by cheap local costs and
checks a bounded shortlist with actual whole-payload BPE, still verifying
exact decoding. It can miss some transport compression opportunities; that
does not change the actual routed text. Large PNG assets use a faster lossless
attempt and generated PDF PNG previews are not recompressed again just to
save ZIP bytes. No image is dropped or downsampled by this change.

## Quick Kaggle replay

Upload this ZIP as a new private dataset. Keep the previous benchmark output
folder, if it is still available. Execute the cell in KAGGLE_PHRASE_RUN.md.
It chooses the new project by this file, not by the older benchmark script.
The replay uses saved canonical.md and model_ready.md from each prior file:
same token baseline, exact prior-vs-new BPE comparison, no OCR or model
reload. It may choose the previous output unchanged when no candidate wins.
For a full new benchmark, run kaggle_benchmark.py as described in the same guide.

Do not interpret replay timing as full pipeline timing. Do not claim a
guaranteed percentage; some unique documents, codes, and images will remain
unchanged. The new real 18-file aggregate must be measured on Kaggle.
