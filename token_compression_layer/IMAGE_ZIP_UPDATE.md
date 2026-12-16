# Askly: Image-aware ZIP compression update

This revision extends the previous working MarkItDown-style AST/ADT service. It does not add neural models, RAG, or context selection.

## What is fixed

- Word (.docx): image parts inside `word/media/` are extracted directly from the DOCX's internal ZIP and included in the lightweight export. Normal inline images have working Markdown links.
- PowerPoint (.pptx): native slide image resources inside `ppt/media/` are included, and regular picture shapes receive valid Markdown links.
- PDF: embedded image xrefs are included and linked by page. Some vector drawings, masks and unusual PDF image representations are not fully reconstructed as standalone visuals; original PDF remains in the full export.
- Standalone PNG/JPEG/WEBP: image bytes are included as an asset, with Markdown reference.
- PNG: optional lossless PNG stream optimization is accepted only if it is smaller and produces identical pixels. JPEG / already compressed images are preserved as-is; no quality degradation or fake savings.
- ZIP packaging: `Lightweight ZIP + Images` contains Markdown, ADT code, manifest, image assets; `Full ZIP` adds the original file for exact source preservation. Both exports are tested for ZIP integrity.
- HTML interface: separate original KB, asset KB before/after, image count; existing text token reduction is displayed separately.

## Important distinctions

* `.zip` / `.adt.gz` saves *transport/storage bytes*. It is **not** a normal textual prompt and does not automatically lower the AI provider's token bill.
* Embedded image placeholders have been replaced with Markdown image links where the extractor knows the position. The linked files are provided in `payload/assets/` within the ZIP.
* The compact markdown only reconstructs the **converted Markdown**, not the original binary DOCX/PDF/PPTX. Use the full ZIP for original-byte preservation.
* No OCR is done on embedded Word/PPTX images. Image OCR for separately uploaded pictures and textless PDF pages remains optional and requires Tesseract.
* Some DOCX pictures in headers, tables or floating shapes may be packaged but not precisely linked in Markdown. For these or unsupported embedded structures, inspect the original file.
* PDF vector graphics are not necessarily present in image extraction. Preserve the full PDF export where visual fidelity matters.
* ZIP may provide small or zero savings when assets are already compressed JPEG/WEBP.

## Model routing handoff

`payload/model_ready.md` links to `assets/<file>` relative to `payload/`. Extract the lightweight ZIP before supplying the downstream pipeline, then use the Markdown + images in a provider-compatible multipart or file-capable request. Do not send a raw ZIP as if it were plain text.

## API

- POST `/v1/compress/file` (multipart; `file` required, optional `ocr`, `code_compact`)
- GET `/v1/jobs/{id}/slim-export` — lightweight compressed ZIP with image assets
- GET `/v1/jobs/{id}/export` — full ZIP including original
- GET `/v1/jobs/{id}/model-ready` — model-ready Markdown (images are separate assets)
- GET `/v1/jobs/{id}/readable` — exact decoded/converted Markdown
- GET `/v1/jobs/{id}/compact` — optional ADT1 compact textual payload
- POST `/v1/decode` — exact reconstruction to Markdown

## Run

Unzip, open the folder in PowerShell, run `./START_WINDOWS.cmd`. Open http://127.0.0.1:8090/.
