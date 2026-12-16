# Askly - Model-ready image-reference and ZIP payload improvement

## What was fixed

1. **Short image references:** After converting DOCX, PPTX, PDF, or images to Markdown, the service assigns verified short media names, e.g. `assets/word/media/image12.png` -> `assets/a/12.png`. It changes Markdown image links only (not code fences), includes a mapping in the manifest, and checks that the original converted Markdown can be restored exactly. This is structural path/asset-reference optimization, not image-token compression.
2. **Duplicate image bytes:** Repeated identical image assets share one image file in the output ZIP. Media references in Markdown still resolve and appear in the same order.
3. **Smaller lightweight ZIP:** Contains one model-ready Markdown file, optimized images, manifest and README. It no longer redundantly packages readable Markdown, compact text and a gzip copy of the same text. The full ZIP retains the reversible AST/ADT text, original converted Markdown and unchanged source.
4. **Correct metrics:** The UI compares all original converted Markdown tokens to complete model-ready Markdown tokens, counts the bytes in the *actual* lightweight ZIP, and separates text-token, image-byte, and ZIP-size measurements.
5. **No additional AI model**, RAG, vector DB or context selection.

## Measured sample (bundled project not required to reproduce)

File: `C- LAB-6 habiba.docx` from the test workspace.

- Original document: 1,665,660 bytes.
- Original converted Markdown: 798 **estimated** tokens.
- Model-ready Markdown with verified short asset paths: 748 **estimated** tokens.
- Text-token reduction attributable primarily to short image refs: 6.27% (NOT solely AST/ADT shared-text factoring).
- Embedded image resources: 24.
- Actual lightweight ZIP: 1,283,114 bytes.
- ZIP is approximately 23% smaller than DOCX, but may omit visual/layout details not captured by conversion.
- Exact roundtrip verified for Markdown using the reversible mapping plus AST/ADT decoder. No claim of exact original DOCX reconstruction from the lightweight ZIP.

On a largely unique text document with no images, exact lossless Tree/Map/List factoring may still result in 0% text-token reduction. This is expected and is not solved by increasing compression labels.

## Run

Extract this ZIP to `G:\Askly_AST_ADT_Payload_Optimized`, open PowerShell, then:

```powershell
cd "G:\Askly_AST_ADT_Payload_Optimized"
.\START_WINDOWS.cmd
```

Visit http://127.0.0.1:8090/ . If the ZIP extracts into a nested directory, `cd` into the directory containing `START_WINDOWS.cmd`.

## API

`POST /v1/compress/file` multipart `file`; options `ocr`, `code_compact`.

The response contains `original_converted_markdown_tokens`, `model_ready_text_tokens`, `model_ready_token_reduction_percent`, `lightweight_zip_bytes`, image asset counts, and `exact_markdown_reconstruction_verified`.

`GET /v1/jobs/{job_id}/slim-export`: small self-contained ZIP with Markdown and its referenced image files.

`GET /v1/jobs/{job_id}/export`: full audit ZIP with original document and reversible AST/ADT representation.

## Important limitations

- No OCR unless explicitly enabled; Tesseract is external and OCR text is unverified.
- Some Word floating media, vector PDF elements and slide diagrams may not export as textual Markdown; preserve the original for fidelity.
- Model provider must accept Markdown and images as supported inputs. It will not automatically decode ZIP or ADT references.
- `word_punctuation_estimate` is **not** an exact AI tokenizer; compare actual provider usage separately.
- Lossless structural text compression has hard limits for short, low-repetition documents. Do not claim guaranteed gains.


## Safe downstream model handoff

Use `GET /v1/jobs/{job_id}/dispatch` to obtain decoded Markdown and individual image URLs. Do not send ADT1 reference tokens (such as `~0~`) directly to language models. See `SAFE_MODEL_HANDOFF.md`. Structural ADT savings are transport savings, not model-input savings unless the complete decoded text is also shorter.
