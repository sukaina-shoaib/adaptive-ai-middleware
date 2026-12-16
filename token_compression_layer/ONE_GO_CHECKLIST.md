# Askly one-go implementation and verification checklist

This release preserves the source, APIs, Tree/List/Map codec, and Markdown output. No additional language or vision model is introduced.

- [x] Code: generic source structural Tree/List/Map inventory and original-source preservation for dozens of common programming-language extensions. Python uses built-in AST; optional `tree-sitter-language-pack` gives syntax parsing for supported languages. **Not semantic-equivalent AST rewriting for every language.**
- [x] Code: optional Python AST rewrite remains opt-in and fails closed on comments, AST change, or estimated token increase.
- [x] Documents: DOCX/PPTX/PDF/XLSX/plain/Markdown and Jupyter `.ipynb` conversion with explicit content-incompleteness warnings.
- [x] Images: JPEG/JPG/JFIF, PNG/APNG, WEBP, GIF, TIFF/TIF, BMP, ICO, SVG, AVIF, HEIC/HEIF (last two depend on installed decoders); retain original bytes, preserve safe lossless PNG optimization.
- [x] SVG: package vector bytes; extract literal `<text>` elements if possible; do not claim image semantics or automatically execute/load external resources.
- [x] OCR: optional status check and extraction where Tesseract/Pillow supports it; first 20 animated frames; never claim unverified OCR is guaranteed correct. A provider may not support every image type.
- [x] Markdown: reversible ADT codec plus safe/optimized/experimental model-readable outputs, no worse estimated token result selection.
- [x] Token reporting: distinguish estimated text tokens, exact BPE if local `tiktoken` installed, asset bytes, ZIP bytes, and unmeasured provider vision tokens.
- [x] Integration: API accepts files, dispatches text and separate image bytes/URLs, exports original/compact packages; tests exercise endpoints.
- [x] Benchmark: `python benchmark_all.py`, synthetic mixed corpus plus optional filenames; verifies exact source recovery in original package and text round trips; never treats ZIP byte savings as model token savings.
- [ ] ON USER PC: install OCR binaries and Python binding for scanned content (`python -m pip install pytesseract` inside venv; install Tesseract OCR separately and restart). Optional `pillow-heif` for HEIC/HEIF and optional `tree-sitter-language-pack` for language-specific syntax parsing. These are not required for the default server.
- [ ] ON USER PC: test your actual PHP/Java/C++/JS/TS/Go/Rust code and images, then compare downstream model answers and exact provider token usage. Provider APIs / model access are not bundled.
- [ ] ON USER PC: integrate and validate against actual Askly Model Routing, including vision-format adaptation and output quality. An API payload contract is provided, but no actual AI provider calls are implemented here.

**Limitations:** Language-neutral lexical structure is not semantic AST for every language. Provider-specific token counts and semantic equivalence of experimental shared references require real downstream benchmarks. Scanned PDFs may need OCR to recover text; original PDF remains in Full ZIP.

## December safety patch checklist

- [x] Reference glossary never rewrites source-code files or fenced code/literal blocks.
- [x] Safe model-ready output and API remain the default.
- [x] OCR status only checked as a warning when requested.
- [x] Windows OCR adapter installer and self-test included.
- [x] Extended regression suite: 108 tests pass in local Python environment.
- [ ] Native Windows Tesseract binary: user must install and run checker.
- [ ] Actual selected-provider tokenizer and AI-answer equivalence: needs integration.
