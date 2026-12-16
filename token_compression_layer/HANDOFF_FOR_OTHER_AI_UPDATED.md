# Handoff - Askly compression next phase

The latest stable Python/FastAPI Askly Token Compression microservice runs on port 8090. Keep the existing input/output API, current AST/ADT codec and images-with-Markdown packaging. It already passes 30 tests. The `RELEASE_NOTES.md` describes new short reversible image paths, identical-image deduplication and actual ZIP-size metrics.

## Project rules

- Main research contribution is **genuine AST and ADT Tree/Map/List structural compression**. Do not merely instantiate an AST with no impact on compression.
- Files: PDF, DOCX, PPTX, TXT, MD, code, and images. Preserve text, numbers, requirements, code, tables and the images that can be extracted.
- Model-free Token Compression microservice. No LLM, pretrained models, RAG, context selection or model-context chunking.
- Use simple OOP and a layered microservice; do not modify submitted Askly UML or unrelated services.
- Do not insert hardcoded phrase dictionaries or unverified semantic paraphrasing.
- Preserve original documents in full export. Do not confuse converted Markdown exactness with original binary-file equivalence.

## Honest existing results

For a screenshot-heavy Word lab, original Markdown was 798 estimated tokens; short image paths resulted in 748 estimated tokens, 6.27% lower. The actual lightweight ZIP was 1,283,114 bytes vs original 1,665,660 bytes. These savings come mostly from image assets and references, NOT a dramatic text AST result. A unique-text Markdown or short document can still have 0% lossless text reduction.

## Future engineering work

1. Build a real Markdown AST with parsed sections/lists/tables/code spans; measure **marginal** compression gains by Tree factoring, Map interning, List sequence deduplication and path optimization as separate ablations.
2. Optimize exact reversible representation without fabricating token savings: compare multiple safe encodings including dynamic grammar/repeated-suffix factoring. Reject outputs if payload including dictionary and decoding instructions is larger.
3. Improve Word and PowerPoint table/media fidelity and PDF reading order, with fixtures and regression checks. Preserve screenshot readability and attachment integrity.
4. Add manifest validation for **all** Markdown references plus unique-image-digest integrity; audit original vs converted content.
5. Consider separate storage/transport compression (gzip/brotli/ZIP) but never claim its output reduces AI billed tokens automatically.
6. For each input report original bytes, raw converted Markdown bytes, model-ready bytes and tokens, compact reversible ADT bytes and tokens, image bytes before/after, ZIP bytes and processing time.
7. For 0% cases, **report 0% truthfully**. Lossless compression cannot guarantee savings on arbitrary unique data.

Deliver complete source ZIP, PowerShell launcher, API integration tests, and benchmark CSV on unseen documents. Use the current project as baseline; do not replace it with an unrelated implementation.
