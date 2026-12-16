# Askly model-ready token optimization (December 2026)

## What changed

1. Default **PDF and PPTX** model-ready Markdown now tests an additional AST/ADT-inspired **page-indexed repetition factoring** candidate. It moves *verbatim identical* repeated, non-OCR document lines into a clearly labeled end index with their exact source page/slide locations (using ranges). It is only selected if it reduces model-ready token count. No phrase dictionary, language-model rewrite, or unsupported ADT reference is used.
2. The canonical ADT1 storage format and source image references remain recoverable as before. Code files, direct user prompts, fenced code, uncertain OCR transcriptions, images, and unique text are not factored. Page-indexed consolidation can change discourse ordering; **it is not proven semantically equivalent for arbitrary model questions**, and the original Markdown is retained in Full ZIP.
3. UI now explains why JPEG/PNG image byte savings and model image-token cost are separate from Markdown placeholder tokens.

## Measured comparison using the user's pasted long PDF test log

From `Pasted text(20261215-184042).txt`, the **already-converted** PDF Markdown contains **26,869 word-punctuation estimated tokens**. Its *previous optional optimized* Markdown contains **26,359**. Running the new repeated-page factoring over this text produces **25,342** estimated tokens, i.e. **5.68%** fewer than the original converted Markdown. It factored 28 repeated lines found in 164 page occurrences, consolidating them with their page numbers. This is an **offline comparison on pasted Markdown**, not an OCR re-run against the source PDF, and **not** a semantic validation benchmark. A real rerun may differ due to OCR or tokenizer changes.

## Important limitations

- No fabricated target. Some files will still show 0%, especially image-only documents where text consists of a single Markdown image pointer.
- Image-token savings **cannot** be calculated from text-only Markdown tokens; the vision model/provider may count image patches differently. No silent lossy JPEG changes are applied.
- `word_punctuation_estimate` is not an exact model tokenizer. For exact counts for OpenAI cl100k-family use `INSTALL_TOKENIZER_WINDOWS.cmd` (the target provider may have a different tokenizer).
- Compression does not guarantee identical downstream answers. Run question/answer equivalence tests against the source, and inspect the consolidated repeated-statement index for context-sensitive questions.
- OCR transcripts are unverified. Original image assets remain available, and vision models should receive image data, not just `assets/...` pointers.

## Running on Windows

From the extracted `Askly_SDTC_One_Go` folder:

```
.\FIX_OCR_WINDOWS.cmd
.\CHECK_OCR_WINDOWS.cmd
.\START_WINDOWS.cmd
```

Open `http://127.0.0.1:8090/`, enable OCR, and upload the PDF. Check `Safe Model-ready.md`, not the ADT transport or ZIP-size reduction, to evaluate actual routed text tokens.
