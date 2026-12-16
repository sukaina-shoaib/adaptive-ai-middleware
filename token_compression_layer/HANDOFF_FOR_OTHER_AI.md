# Askly AST/ADT Markdown Compressor — Handoff Specification

## Goal
Develop a model-free, AST/ADT-centered Token Compression microservice compatible with Askly. Keep the overall submitted use-case/UML diagram unchanged. The user does NOT want RAG, context selection, a new language model, or model-context-window-based chunking in this layer.

## Current architecture
Input Processing -> Intent Detection -> Prompt Optimization -> **Token Compression** -> Model Routing -> Parallel Dispatch -> RAG (separate existing service) -> Synthesize Answer -> Final View.

This microservice receives files or text, converts compatible documents into compact Markdown, builds a Markdown syntax tree, applies exact reconstructable Tree/Map/List structural factoring, validates, then outputs a compact payload plus a readable variant for downstream services. Original files remain untouched. Source language code uses Python AST validation only when safe and explicitly opted in.

## Supported formats
PDF, Word DOCX, PowerPoint PPTX, Excel XLSX, TXT, MD, JSON, CSV, Python and several source-code types; PNG/JPEG/WebP are preserved and optionally OCR'd using installed Tesseract. **Do not claim visual content was preserved by the text-only Markdown**. Images are retained in the original or separate asset bundle.

## Current measured behavior
- Real user Lab 04 Word result in previous release: 4,395 -> 4,354 estimated tokens, 0.93% additional ADT compression, converted Markdown 25,116 bytes. This number excludes the original DOCX/media.
- In this revised codec, when re-running the **pasted readable Markdown text** from that result (not the original DOCX): 4,395 -> 4,344 estimated tokens, seven shared entries. No new live DOCX benchmark is claimed.
- `compact.md` is an exact decodeable ADT1 text format. `model_ready.md` includes references plus definitions ONLY if that entire text is smaller than the original Markdown; otherwise it falls back to the plain Markdown.
- `compact.adt.gz` is a compressed byte stream for transfer/storage. The model cannot directly understand it; it needs decoding, so its KB savings are NOT AI-token savings.

## Must improve (ranked)
1. **Document syntax tree / Tree ADT:** Properly parse Markdown headings, table blocks, lists, fenced code and ordered slide sections; do not merely count AST nodes. Detect equivalent *exact* subtrees and share them without changing ordering or content.
2. **Map ADT:** Intern repeated table cells, headings, headers, text spans and multi-line structures. Dictionary reference creation must be dynamic; no hardcoded replacement phrases, synonym tables or domain-specific special cases. Every dictionary byte and reference counts toward the compressed payload.
3. **List ADT:** Detect repeated contiguous sequences, list templates, repeated table-row structures, and repeated section patterns. Keep all entries and their order exactly. Use a proper decoder and round-trip verification.
4. **Conversion quality:** Preserve the order and values of paragraphs, text, tables, equations, headings and code. For PDF, document layout is not universally reconstructable from Markdown. For Word/PPT, associate retained images with the appropriate document locations. Avoid invented table headings or accidental rewriting; preserve originals.
5. **AI payload:** Distinguish (a) original file bytes, (b) extracted Markdown bytes, (c) compact ADT bytes, (d) `.gz` transport bytes, (e) whole model-readable string's measured tokens. Never claim converting 1 MB DOCX to 25 KB Markdown is lossless when embedded images are excluded.
6. **Validation:** Byte-for-byte `decode(encode(markdown))==markdown` plus preservation of original file hashes, ordered table-cell values and syntax-valid code. No semantic-model validation is allowed. Return unchanged content when no smaller valid output exists.
7. **Metrics:** Run exact BPE with optional `tiktoken`/`cl100k_base`; otherwise clearly label estimator. Report separate compression percentages for each stage and whether model-ready payload is truly smaller.
8. **Performance:** Avoid quadratic scanning of all overlapping text spans. Bound dictionary candidates and use deterministic reusable candidate scoring; benchmark against repeated tables, large documents, Markdown and code.
9. **Testing:** Use unseen DOCX/PDF/PPTX/TXT/MD/JSON/CSV/XLSX, scanned pages, multilingual input, many images, corrupted files and nested Markdown. Ensure ZIP exports include all required assets and original bytes. Test Windows PowerShell launcher and localhost API.

## Non-goals / hard constraints
- NO RAG/vector DB or relevance selection in this microservice.
- NO new pretrained language models, LLM APIs, Qwen inference, LLMLingua or hardcoded linguistic replacements.
- Do NOT modify submitted UML diagrams, rearrange pipeline or change existing microservices.
- Do NOT fabricate token savings. Structural compression may legitimately achieve 0% on unique, information-dense documents.
- A gzip-compressed `.md` is not directly readable by an AI model unless a downstream service decodes it first.

## Task for implementing AI
Modify the supplied source with an actual runnable improvement, preserving the existing UI and API (`/v1/compress/file`, `/v1/compress/text`, `/v1/decode`, `/v1/jobs/{job_id}/export`). Provide a single downloadable ZIP, detailed tests, Windows installation steps, and honest benchmark tables separating conversion, structural compression and model-ready payload savings.
