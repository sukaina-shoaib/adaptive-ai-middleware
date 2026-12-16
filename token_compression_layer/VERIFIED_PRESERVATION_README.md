# Askly SDTC: Verified Preservation Release (15 December 2026)

## What is proven

- 115 automated tests passed in the build environment.
- The ADT compression codec returns byte-for-byte identical **converted Markdown** when decoded; image alias maps also permit reconstruction of the converter's Markdown.
- Full export contains original uploaded source bytes. This is distinct from Markdown reconstruction.
- Code files are preserved by default; Python AST rewriting requires explicit opt-in; source code references are disabled in experimental reference mode.
- Model Routing now performs a pre-handoff integrity gate. It checks exact Markdown recovery and that image reference occurrences resolve to packaged assets, and rejects tampered/unresolvable references.
- Vector PDF drawings now trigger a supplementary rendered page image on the first 25 pages, even when that PDF page also has native text. The raster preview is NOT vector-exact.
- OCR functional test now uses a readable high-contrast image and fails if recognition fails. A real generated PNG was successfully OCR'd in the build environment and both the text and visual image were retained. This does NOT prove accuracy for every real scan or user's Windows installation.
- OCR status explicitly indicates whether OCR was **requested** per job. When not requested, absence of pytesseract is not presented as a failed OCR run.
- `benchmark_all.py` now prints separate counts for Markdown, safe model-ready, optimized, experimental references, tokenizer type, and tested handoff integrity.
- `INSTALL_TOKENIZER_WINDOWS.cmd` optionally installs `tiktoken` for exact cl100k_base encoding counts. These counts are exact for that tokenizer, not necessarily for other AI providers.

## What is NOT proven

- Original Word/PDF/PowerPoint visual or semantic equivalence after conversion to Markdown. Layouts, tables, animations, images and vector artwork can have limitations; the complete original source is preserved in the **full** ZIP.
- General-language code AST rewriting: other languages use lossless structural parsing; not semantics-proven rewriting.
- AI model interpretation of experimental shared ADT references. They are NOT the default model input, and automatic LLM semantic equivalence testing is not possible without the chosen provider, credentials and expected-answer data.
- OCR accuracy on arbitrary text, handwriting, rotated scans or diagrams; native Tesseract must be installed on your PC.
- Vision tokens charged by downstream AI, or billed model input tokens for models using another tokenizer.

## Windows instructions

1. Extract the ZIP into `G:\Askly_Verified` (create the destination folder first).
2. Run `START_WINDOWS.cmd` in the extracted `Askly_SDTC_One_Go` folder.
3. Optional: Run `INSTALL_OCR_WINDOWS.cmd`. Install native Tesseract for Windows separately, then run `CHECK_OCR_WINDOWS.cmd`. **Restart the server** after installation because the OCR status is cached.
4. Optional: Run `INSTALL_TOKENIZER_WINDOWS.cmd` for cl100k_base exact text token counting.
5. Run `VERIFY_INTEGRITY_WINDOWS.cmd` for the test suite and local benchmark. The verifier installs optional pytest/httpx packages into the chosen virtual environment if necessary.
6. On each result, inspect `handoff_audit` in the JSON metadata and use `mode=safe` for downstream Model Routing unless experimental reference comprehension has been verified.

## Concrete checked example

`C- LAB-6 habiba.docx` (real user-supplied example in build environment): original converted Markdown 798 estimated text tokens -> default safe model-ready Markdown 698, a reduction of 12.53%; exact converted Markdown reconstruction and default handoff integrity both passed. This is NOT 12.53% AST/ADT-only saving and does not count vision tokens.

## Why 0% can be correct

For a short code file or image-only input, there may be no safe text repetitions. Forcefully dropping instructions, code characters or image content would be an error. Compression should fall back to the unaltered readable content instead of inventing a token saving.
