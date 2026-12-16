# Supported input types and honest limits

## Source code

Python `.py .pyw .pyi` (native `ast` parsing and opt-in syntax rewrite), JavaScript `.js .jsx .mjs .cjs`, TypeScript `.ts .tsx`, C `.c .h`, C++ `.cc .cpp .cxx .hpp .hxx`, C# `.cs`, Java `.java`, Go `.go`, Rust `.rs`, Ruby `.rb`, PHP `.php`, Swift `.swift`, Kotlin `.kt .kts`, Scala `.scala`, Shell `.sh .bash .zsh .fish`, PowerShell `.ps1`, Batch `.bat .cmd`, SQL `.sql`, HTML `.html .htm`, CSS `.css .scss .less`, R `.r`, Dart `.dart`, Lua `.lua`, Perl `.pl .pm`, Erlang `.erl .hrl`, Haskell `.hs .lhs`, F# `.fs .fsx`, VB `.vb .vbs`, Julia `.jl`, Clojure `.clj .cljs .cljc .edn`, Groovy `.groovy`, Zig `.zig`, Nim `.nim`, Elixir `.ex .exs`, Make/CMake `.make .mk .cmake`, GraphQL `.graphql .gql`, Protobuf `.proto`, TeX `.tex`, Vue `.vue`, Svelte `.svelte`, and more in `source_tree.py`. Jupyter `.ipynb` cell extraction is included.

**Accuracy limit:** All recognized source files are preserved exactly as canonical source in the Full ZIP; language-neutral lexing inventories lines, identifiers, and delimiters. With optional `tree-sitter-language-pack`, compatible languages can also obtain an AST parse report. This is **not** equivalent to performing semantic-preserving AST rewrites across every programming language. Only Python has opt-in guarded rewriting.

## Images

PNG/APNG (`.png .apng`), JPEG (`.jpg .jpeg .jfif .pjpeg .pjp`), WEBP, GIF, BMP, TIFF (`.tif .tiff`), ICO, SVG, AVIF, HEIC and HEIF.

- Raster decoding depends on the Pillow installation and its compiled codecs. Optional `pillow-heif` may be necessary for HEIC/HEIF. Unsupported codec or corrupted input produces an explicit error instead of guessing.
- SVG remains **vector source**, can expose native `<text>` content, and is served with a safe download disposition. SVG may contain external dependencies or scripts; do not assume it is safe to display or send to every provider.
- The source raster/vector is retained. PNG can be optimized only after pixel-exact comparison. Animations and multipage TIFFs preserve their original bytes; not every downstream vision provider accepts animations or TIFF.
- OCR is opt-in using separately installed native Tesseract plus `pytesseract`; OCR transcripts are unverified. SVG OCR via rasterization is not included.

## Documents

PDF, DOCX, PPTX, XLSX, TXT, Markdown, XML, JSON, JSONL, CSV, TSV and supported source-code files. Markdown views do **not** recreate source layout, chart styling, animations, document attachments or notebook outputs. Source is retained in the **Full ZIP**.

## Integration

`GET /v1/jobs/{job_id}/dispatch?mode=safe&include_image_data=true` exposes decoded text and image bytes. Another microservice must adapt content to the selected provider's accepted file/image types. Token counts are estimates unless a local `tiktoken` encoder is installed; even then, provider vision billing remains unmeasured.

## Audio
Standalone integer PCM WAV (.wav/.wave), 8/16/24/32-bit, mono or multichannel,
up to 50 MiB. Exact sample-wise delta encoding plus zlib is compared against
plain zlib and raw WAV, with the smallest representation selected. The
decoder restores the entire original WAV including metadata. Audio bytes are
not model tokens. No transcription or MP3/FLAC/etc. conversion.
