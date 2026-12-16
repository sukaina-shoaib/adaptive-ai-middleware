# Latest release: phrase-level AST/ADT optimization

Start with PHRASE_UPGRADE.md and KAGGLE_PHRASE_RUN.md. See PHRASE_VERIFICATION.md for actual measured results. The new release measures full model-ready glossary cost and preserves canonical output.

# Current release: AST/ADT Kaggle fix

Read KAGGLE_RUN.md for the exact run procedure and real-checkpoint benchmark.
MiniLM and DeBERTa NLI assist document AST block factoring; no LLM generation,
RAG or context selection is performed. Canonical dispatch is available as
mode=canonical. Historical notes below describe older releases and do not
override this current release.

> OCR quality safeguards: see [OCR_QUALITY_RELEASE.md](OCR_QUALITY_RELEASE.md).

# Release: Reversible Structural Transport Improvement

The new release adds an **exactly decodable `.askly` binary transport** to both ZIP exports. The codec compares gzip of the canonical Markdown and gzip of the Tree/Map/List ADT payload, choosing the smaller. This can reduce *transport bytes* on largely unique content even when text-token reduction remains 0%. It never claims gzip savings are AST/ADT token savings. The downstream API still returns readable decoded Markdown. See `STRUCTURAL_TRANSPORT_FIX.md`.

> **Release update:** See [RELEASE_NOTES.md](RELEASE_NOTES.md) for short reversible image paths, duplicate-media deduplication, actual lightweight ZIP metrics, and realistic measured results.

# Askly - MarkItDown-style AST/ADT Compression Microservice

This is a **new, standalone Token Compression layer** for your Askly project. It is **not** a modification of the old LexADT React application and it does **not** implement RAG, context selection, generative-model inference, or token-window chunking. MiniLM and DeBERTa assist eligible document candidate discovery and validation.

**Workflow**: PDF / DOCX / PPTX / TXT / Markdown / code / spreadsheets -> structured extraction -> lightweight Markdown -> Markdown syntax tree -> Tree/List/Map ADT shared-text factoring -> byte-exact validation -> compact `.md` / model-ready `.md`.

Microsoft MarkItDown is **inspiration only**; its package is not required or imported. The original files are always retained as a separate backup. No hardcoded sentence dictionary, synonym table or generative LLM is used. Two permitted pretrained classifiers assist AST/ADT.

## Run on Windows using PowerShell

1. Download and extract the ZIP to `G:\Askly_Markdown_AST_ADT_Layer`.
2. Install Python 3.10 or newer if needed, with Python added to PATH.
3. Open PowerShell:

```powershell
cd "G:\Askly_Markdown_AST_ADT_Layer"
.\START_WINDOWS.cmd
```

The first run creates a Python virtual environment and installs packages from `requirements.txt` (internet required). On later runs, it reuses them. Then open **http://127.0.0.1:8090**.

For API documentation: **http://127.0.0.1:8090/docs**.

If PowerShell cannot find the folder, check whether the ZIP extraction created an extra nested folder. Open the directory that contains `START_WINDOWS.cmd`.

## UI workflow

- **Compress file**: choose `.pdf`, `.docx`, `.pptx`, `.txt`, `.md`, `.json`, `.csv`, `.xlsx`, code or image; choose optional OCR for scanned pages/images. The interface shows `Markdown before`, `ADT after`, and `Model-ready` payload.
- **Compress text**: paste Markdown or ordinary TXT directly.
- **Compact.md**: the truly reversible `ADT1` dictionary format, or ordinary Markdown if the dictionary was not efficient.
- **Readable.md**: the full Markdown produced by conversion and exactly reconstructed by the ADT decoder.
- **Model-ready.md**: includes human-readable reference definitions only when the whole result (including instructions) uses fewer estimated tokens than ordinary Markdown. Otherwise, this is plain Markdown. A provider may still behave better with `readable.md`.
- **Export ZIP**: contains compact, readable and model-ready Markdown, a manifest and the **unaltered source file** under `original/`.

The model-ready file is a text payload to hand to your existing **Model Routing -> Parallel Dispatch** services. This layer only *prepares* it; it never calls a model.

## Why original byte size and model tokens are different

A 1.6 MB DOCX with 24 screenshots can become a 3 KB Markdown **text-only** representation, but the pictures are **not present in the 3 KB file**. Those images remain preserved in the original attachment, inside Export ZIP. Do not claim this is a complete lossless replacement for the original DOCX or that its visual content has been compressed by 99.8%.

`ADT1` is byte-reversible **relative to the extracted Markdown**, not necessarily relative to the original PDF's visual layout or OCR. A 0% reduction on unique text is a valid result.

## AST and ADT contribution

- **Markdown syntax tree (AST-like parse tree)**: discovers headings, ordered blocks, lists and fences; builds hierarchical section nodes and generates repeated-subtree candidates.
- **Tree ADT**: compares and factors identical hierarchical sections / document blocks.
- **List ADT**: preserves the order of blocks and every reference occurrence for reconstruction.
- **Map ADT**: stores identical candidate strings once and references them as `~0~`, `~1~`, etc.
- **Python AST**: validates actual parse-tree equivalence before optional syntax compaction. Code comments disable compaction, and all source code remains recoverable in the original backup.
- **Validator**: decodes every compressed candidate and compares it against the entire extracted Markdown **exactly**. The compressor accepts only candidates that beat the baseline **after dictionary definitions are included**.

## API examples

**POST `/v1/compress/file`**: multipart `file=<bytes>`, `ocr=false`, `code_compact=false`.

**POST `/v1/compress/text`**:

```json
{"filename":"notes.md","text":"## Public cloud\nClouds offer elasticity.\n\n## Private cloud\nClouds offer elasticity.\n"}
```

**POST `/v1/decode`**:

```json
{"payload":"ADT1\t~\t[\"repeated text\"]\n~0~\n"}
```

**GET `/v1/jobs/{job_id}/compact`** - compressed raw ADT or Markdown text.

**GET `/v1/jobs/{job_id}/model-ready`** - model-facing Markdown.

**GET `/v1/jobs/{job_id}/readable`** - exactly reconstructed Markdown.

**GET `/v1/jobs/{job_id}/export`** - ZIP with originals and manifest.

**GET `/v1/health`** - health, generative model_calls=0, neural availability and RAG=false.

The demo uses ephemeral in-memory jobs; it has no database and is **not internet-facing production software**. It should be run on localhost. Your existing Askly API gateway should authenticate callers and impose upload limits before deployment.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx
.\.venv\Scripts\python.exe -m pytest -q
```

To install **exact OpenAI cl100k_base BPE counting** (optional):

```powershell
.\.venv\Scripts\python.exe -m pip install tiktoken
```

Without `tiktoken`, the interface explicitly labels counts as `word_punctuation_estimate` rather than claiming exact model tokens. Since different models and providers have different tokenizers, model bills may differ.

## OCR and visual limitations

- Scanned PDF or image OCR is optional and requires the native Tesseract executable plus `pytesseract`. OCR transcriptions may be inaccurate. Original images/files are always retained.
- Embedded DOCX/PPTX image OCR is **not implemented** in this package; their media is kept in the original document. Tables and complex layouts may lose visual formatting when converted to Markdown.
- Visual diagrams, equations and pictures cannot be represented completely as text without additional vision processing. This is a **text-focused Markdown representation**, not lossless visual-document compression.
- AST/ADT can only shrink repetitive information. An information-dense CV often sees little or no additional lossless text compression.
- Dictionary references may be difficult for a downstream model. `model_ready.md` chooses plain Markdown when the model-readable reference format is not smaller. Always measure and validate with your selected model if reliable interpretation matters.

See `VERIFICATION.md` and `INTEGRATION_GUIDE.md`.

## Image-aware ZIP exports (latest update)

See [IMAGE_ZIP_UPDATE.md](IMAGE_ZIP_UPDATE.md). The browser now has two ZIP downloads:

- **Lightweight ZIP + Images**: complete converted Markdown plus extracted image files, without the original file.
- **Full ZIP**: the same files plus the original source to preserve all document layout and data exactly.

No AI inference, RAG, or context selection runs in this layer. Text-token savings and image-file byte savings are distinct.


## Safe downstream model handoff

Use `GET /v1/jobs/{job_id}/dispatch` to obtain decoded Markdown and individual image URLs. Do not send ADT1 reference tokens (such as `~0~`) directly to language models. See `SAFE_MODEL_HANDOFF.md`. Structural ADT savings are transport savings, not model-input savings unless the complete decoded text is also shorter.


## Optional model-readable compression

See `MODEL_READABLE_OPTIMIZER.md`. The UI shows two model text outputs: safe decoded Markdown and an optional token-selected readable presentation. The canonical reversible ADT output is never overwritten. New endpoint: `GET /v1/jobs/{id}/model-optimized`.

## Content integrity and AST/ADT attribution (new)

Open **CONTENT_FIX_NOTES.md** for details. The conversion reports its visual-content limitations in the interface and through `GET /v1/jobs/{job_id}/content-audit`. Every ZIP contains `payload/content_audit.json`. Separate `ast_adt_text_only_tokens_saved` from the larger formatting, image and package-size savings.


## Multimodal safe routing update (2026-12-15)

See `MULTIMODAL_SAFETY_FIX.md`. For scanned pages and images, OCR is optional; both
Python `pytesseract` and native Tesseract need to be installed. GET `/v1/health`
reports status. For image-capable Model Routing, GET
`/v1/jobs/{job_id}/dispatch?include_image_data=true` includes actual image
base64 + MIME; default dispatch avoids large JSON by returning asset URLs.
The routing microservice must pass images to the provider's supported vision
API. Image token usage cannot be inferred from Markdown image links.
The ZIP may exceed original size for already-compressed JPG images; the API
reports `package_is_smaller_than_source` and `recommended_transfer`.

## Experimental model-readable AST/ADT reference mode (new)

The existing safe and optimized routing outputs are unchanged. The optional
`GET /v1/jobs/{job_id}/dispatch?mode=references` builds a natural-language
reference glossary from Tree/List/Map dictionary entries, checks full token
cost, and verifies exact decoder recovery. When it provides no saving it
returns the safe model-ready Markdown. The downloadable version is at
`GET /v1/jobs/{job_id}/model-references`. Run `python benchmark_references.py`
to compare repetitive, unique and code examples. For an actual model tokenizer
install optional `tiktoken`; exact counts require the provider's specific
model tokenizer and may differ from cl100k_base.

This is experimental: text recovery by code does not establish an LLM can
reliably interpret reference placeholders. Test actual model task correctness
before using `mode=references` in production. See `REFERENCE_MODE_README.md`.


## One-go extension (December 2026)

See `ONE_GO_CHECKLIST.md` for verified vs externally required checks and `SUPPORTED_FORMATS.md` for language/image extensions. Run `START_WINDOWS.cmd` for UI, `RUN_TESTS_WINDOWS.cmd` for local tests, `CHECK_OCR_WINDOWS.cmd` for native OCR availability, and `python benchmark_all.py` to measure and verify source/ADT round trips. No new AI model, RAG, or context selection.

## Critical safety fix (December 2026)

See `SAFE_CODE_OCR_FIX.md`. Experimental model-readable references are disabled for code files and fenced literal/code blocks so they cannot replace substrings of executable code or syntax. Reversible AST/ADT structural compression remains available. The optional Windows OCR adapter installer and self-test are `INSTALL_OCR_WINDOWS.cmd` and `CHECK_OCR_WINDOWS.cmd`; native Tesseract must be installed separately. This is a verification-safe update, not a guarantee of improved token counts or AI equivalence.

## Verified preservation and honest semantic-validation status

See **VERIFIED_PRESERVATION_README.md**. This build adds a verified handoff audit and code/vision integrity checks. "Exact Markdown reconstruction" does not mean "original document layout recovered" or "LLM answer meaning proven." Actual downstream model validation requires an external Model Routing service.

### Latest OCR fix

Optional OCR now extracts screenshot text embedded in DOCX and PPTX as well as standalone images and scanned PDF pages. On Windows run `FIX_OCR_WINDOWS.cmd` after installing native Tesseract; see `OCR_FIX_INSTRUCTIONS.md` and `OCR_RELEASE_NOTES.md`. No OCR functionality is enabled unless explicitly selected. OCR passages are unverified and should be compared with source images.

## Fast10 upgrade

See [FAST_UPGRADE.md](FAST_UPGRADE.md) and [KAGGLE_FAST_RUN.md](KAGGLE_FAST_RUN.md) for the fast profile, measured runtime target and API bounded-wait behavior.

## Fast11 performance update

See FAST11_UPGRADE.md and KAGGLE_FAST11_RUN.md for the latest changes and fresh benchmark instructions.

## Fast12 audio support

FAST12_UPGRADE.md and KAGGLE_FAST12_RUN.md supersede Fast11 for new testing; Fast11 improvements are included.

## Fast13 prompt mode

See FAST13_UPGRADE.md and KAGGLE_FAST13_RUN.md.
