# Askly AST / ADT - source integrity and structural factoring fix

This release updates the existing standalone microservice. It does **not** install an LLM, RAG, relevance selector or another model.

## Fixed

1. The Markdown source AST now distinguishes nested heading sections, exact list rows, table rows and fenced code blocks, preserving the complete original Markdown string. Repeated structural spans are passed to the existing Tree/Map/List codec. A candidate is accepted only if its entire representation is smaller and decodes exactly.
2. A new **content integrity audit** compares extracted Markdown coverage against information available in the original PDF/DOCX/PPTX. It reports unrepresented vector drawings, charts, embedded objects, layouts, notes, unsupported media, and unreferenced assets when detectable. This does not claim the whole original document is losslessly recoverable from Markdown.
3. Lightweight and full ZIPs include `payload/content_audit.json`; the UI exposes this important limitation instead of making 97%-smaller files look visually equivalent.
4. API includes `GET /v1/jobs/{job_id}/content-audit`.
5. Report now explicitly includes `ast_adt_text_only_tokens_saved` and `ast_adt_text_only_token_savings_percent`, separate from optimized readable Markdown, image bytes, and ZIP savings.

## Actual tests

- 59 automated tests passed, including new source AST tests, PDF vector audit, PPTX visual limitations, DOCX package coverage, API audit and ZIP manifest.
- On available sample `C- LAB-6 habiba.docx`: 798 -> 695 estimated optimized-readable tokens; ADT itself saves **8 estimated tokens** on its separately encoded input.
- On available `INTRODUCTION.docx`: 2226 -> 2224 estimated optimized-readable tokens; ADT itself saves 0 estimated tokens.
- On available `SDTC_PDF_Test.pdf`: 217 -> 216 estimated optimized-readable tokens; ADT itself saves 0 estimated tokens.
- All token counts in this environment use `word_punctuation_estimate`, not an exact model-provider tokenizer.
- A source PowerPoint that is 20 MB and converts to a 600 KB package may have content not represented by Markdown: slide layouts, masters, charts, vectors and OLE. Look at `payload/content_audit.json` before claiming preserved meaning or model-input completeness.

## Run on Windows

Extract the ZIP into `G:\Askly_Content_Fix`, then:

```powershell
cd "G:\Askly_Content_Fix\Askly_AST_ADT_Content_Integrity_Fix"
.\START_WINDOWS.cmd
```

Open http://127.0.0.1:8090/ and upload PDF, Word, PPTX or text.

## Important limitation

No model-free exact-preservation method can guarantee significant text-token savings on a short, unique CV. Gzip reduces transport bytes, not text tokens after decoding. Exact reconstruction concerns converted Markdown, not original DOCX/PPTX/PDF visuals. The original is available only in the full ZIP export.
