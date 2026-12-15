# Layered POC release

Presentation: `presentation_layer/api.py`; business: `business_layer/`; persistence: `persistence_layer/`. No database. Start using `python -m uvicorn main:app --port 8000`. Set `ASKLY_ENV=cloud` and a private `ASKLY_SERVICE_KEY` for cloud use. Existing API fields are retained. The prompt limit is aligned to PE at 24,000 characters; PE also enforces its own token budget.

# Askly — Input Processing Microservice

Python 3.10+ required. From this folder run:

```sh
python -m venv .venv
```
Windows PowerShell: `.venv\Scripts\Activate.ps1` (or use `.venv\Scripts\python.exe` instead of python below). Linux/macOS: `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```
Open http://localhost:8000 for the demo or http://localhost:8000/docs for API documentation. In Swagger, supply `local-demo-key` as the X-Service-Key header. Voice input uses browser speech recognition, where available; the API accepts the resulting transcript, not raw spoken-prompt audio. Audio attachments are preserved unchanged.

## Components
- `main.py`: presentation/API and dependency wiring.
- `business_layer/input_validator.py`: technical validation and modality identification.
- `business_layer/input_processor.py`: business orchestration; accepts validator and storage dependencies.
- `persistence_layer/temporary_file_store.py`: persistence adapter using temporary files; no database.
- `demo.html`: optional local UI.

## Integration contract
Gateway sends multipart POST `/process` with `text`, optional `session_id`, `input_type` (text or voice), and repeated `files` fields. All service calls use X-Service-Key. The response includes exact `text` and `original_text`, IDs, attachment metadata and absolute retrieval URLs. Gateway passes text to Intent Detection, retains the envelope during output and style confirmation, then forwards it with confirmed preferences to Prompt Optimization. SDTC receives engineered prompt and source references. Retrieve original bytes using GET `/attachments/{attachment_id}` with the same service key. Do not pass binary files through the intent classifier. No OCR, PDF/PPT extraction, AST/ADT, prompt cleaning or compression occurs here.

Set ASKLY_INPUT_URL to the service address reachable by downstream services (e.g. http://input-processing:8000 in Docker), ASKLY_STORAGE to a writable private directory, and ASKLY_SERVICE_KEY to a shared secret. The demo is local-only and uses the default key; do not expose it publicly. Production requires gateway authentication, session ownership checks, HTTPS, upload limits at the gateway, malware scanning and storage quotas. Files expire after 24 hours; cleanup runs periodically. Set retention to match pipeline duration. Validation is lightweight: extension allowlist, size, nonempty, PDF header, Office container structure and UTF-8 checks; it does not guarantee that every file is decodable or safe. Other formats are identified by extension. Limits are five attachments, 200 MiB combined, 24,000 prompt characters and 24-hour retention. Per-file limits: documents 50 MiB, presentations 100 MiB, spreadsheets 50 MiB, images 20 MiB, audio 50 MiB, code/text 10 MiB, CSV/TSV 50 MiB. Video is unsupported. All limits are in config.py. Uploads are bounded but the accepted files are held in memory during processing; configure gateway request limits and concurrency before deployment. No downstream API was supplied for live integration, so the gateway must adapt this proposed contract to the actual classifier and prompt optimizer.

## Tests
`python -m pytest -q` checks exact code preservation, attachment retrieval, authorization, blank prompts, invalid PDF headers and voice transcript handling.

## Spelling and audio update

`SpellCorrector` uses cached Damerau-Levenshtein candidate generation and a local word-frequency dictionary. The optional masked-language model ranks ambiguous candidates using nearby words. Original text and corrections are retained. See contextual setup below.

`SpeechProcessor` accepts a transcript from the frontend. The demo uses browser SpeechRecognition; browser support, microphone permission and network access may be required. The backend does not transcribe raw microphone recordings. Audio attachments remain original files (MP3, WAV, M4A, OGG, FLAC; 50 MiB each), available to downstream services. Audio validation is lightweight, not full decoding. No OCR, audio compression or document extraction is performed here.

## Integration hardening update
- JSON and XML are structured_data (10 MiB); SDTC must recognize this modality.
- Optional multipart field auto_correct defaults to true. Set false to preserve text verbatim.
- Basic binary signature checks and Office archive expansion checks are not full integrity checks or malware scanning.
- ASKLY_INPUT_URL must be a reachable internal service URL in container deployments. ASKLY_SERVICE_KEY must be replaced with a secret; the local demo uses the default key only for development.
- API gateway must retain the request during output/style selection and enforce user ownership, authentication, request body limits and rate limits. Shared service key is not end-user authorization.
- Browser speech recognition requires a compatible browser and microphone permission; it may use a remote recognition service. Audio attachments remain unmodified.
- Current API buffers accepted files in memory; production streaming, scheduled cleanup, storage quotas and retention extension are not implemented. Cleanup occurs on requests. Do not deploy publicly as-is.
- No live downstream integration was tested. File signatures do not guarantee that SDTC can parse every accepted format.
- Five pytest tests passed locally, including new signature rejection, structured data and correction opt-out tests.

## INT8 ONNX contextual spelling setup (Windows PowerShell)

Use Python 3.11 or 3.12. From the extracted project folder:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-export.txt
python prepare_model.py
$env:ASKLY_SPELL_MODEL = (Resolve-Path models/spelling).Path
python -m uvicorn main:app --port 8000
```

The preparation command downloads DistilBERT once, exports and quantizes its MatMul weights, saves the tokenizer, and smoke-tests inference. Subsequent runs need only the environment variable and server command. Runtime dependencies are in requirements-context.txt; PyTorch is needed for export, not ONNX inference. The model is not bundled. `/health` reports contextual or dictionary mode. The default without the environment variable is dictionary-only. Invalid model configuration fails startup. Set ASKLY_ONNX_THREADS to tune CPU threads (default 2).

The scorer evaluates single-token candidates only, may abstain, and cannot guarantee intended corrections. Uppercase and mixed-case words are preserved. Work is bounded to 24 unknown-word checks and 8 contextual evaluations per request. No backend raw microphone transcription. Seven existing tests pass without a real model; contextual selection is tested with a fake scorer. Actual export, quantization, accuracy and latency have not been verified in the build environment because model dependencies and weights are unavailable. Production streaming, malware scanning and downstream integration remain pending.

### Revision
Short unknown words now use contextual scoring before dictionary replacement when a model is active. Low-confidence short words are preserved. Previously corrected left context is reused. JSONL/NDJSON and LOG are accepted; plain text supports UTF-8, BOM-marked UTF-16 and Windows-1252. Original bytes are preserved. Contextual thresholds are provisional; tests use a simulated scorer, not actual ONNX weights. Reuse your existing models/spelling directory and set ASKLY_SPELL_MODEL before startup.

## Integration revision
Run with `python -m pip install -r requirements.txt` and `python -m pip install -r requirements-context.txt` if the prepared model is already available. Copy models/spelling from the previous version; export requirements are only needed to prepare a new model. Set ASKLY_SPELL_MODEL to that directory. Run `python -m uvicorn main:app --port 8000`.

The API retains schema 1.0 and adds processing_ms (server processing and queue time after multipart parsing). Uploads are spooled by the HTTP framework, validated one at a time and copied to storage in chunks. This is not full end-to-end streaming. Configure gateway request body limit (e.g. 205 MiB including multipart overhead), authentication, rate limits and TLS. Set ASKLY_SERVICE_KEY to a private shared secret and ASKLY_INPUT_URL to the internal service URL; demo is disabled with a custom key. Use one worker initially to avoid duplicating model memory. Cleanup runs every five minutes during app lifespan. Files expire after 24 hours. The shared service key is not per-user authorization; gateway must enforce ownership. No malware scanner is included. Do not parse untrusted files outside a sandbox downstream.

Configuration templates (.env.example) and YAML are supported; actual .env files and SQLite databases remain unsupported deliberately. The service does not interpret uploaded configuration. Single-character nonempty prompts remain valid because intent clarification belongs downstream. Short spelling candidate coverage and contextual thresholds have changed; real ONNX accuracy is unverified. Tests use a simulated scorer. No new model or hardcoded typo pairs. Run `python -m pytest -q`.

## System integration revision

One multipart POST /process per submission; attachment-only requests return clarification_required=true, duplicate content produces warnings without dropping attachments. Session IDs are validated. Non-ASCII alphabetic prompts bypass English correction conservatively; Roman Urdu is not reliably identified. Model startup failure falls back to dictionary mode; inference failure preserves ambiguous words. The early request guard requires Content-Length and rejects unauthorized or oversized declared requests before form parsing. Configure an actual body-size limit, authentication, rate limiting and upload timeouts at the gateway; Content-Length checks alone are not a streaming limit. Existing file validation reads one complete file at a time; storage copies in chunks. No full malware or corruption detection, per-user authorization, or live ONNX accuracy verification is claimed. Existing models/spelling folder can be reused. Run python -m pytest -q for tests.

## Spelling benchmark
Run `python benchmark_spelling.py` with ASKLY_SPELL_MODEL set. Reports startup, first and repeat latency and exact matches. Real ONNX accuracy remains unverified in the build environment.

## Multi-user POC storage upgrade
Run one Uvicorn worker. Set ASKLY_ENV=cloud and a private ASKLY_SERVICE_KEY.
The trusted gateway must authenticate users, verify session ownership and send
X-User-ID on POST /process and GET /attachments/{file_id}. Retrieval also
requires X-Session-ID matching the stored session. Never expose the service
key or allow browser-supplied identity headers through unchanged. Local demo
mode without a private key is intentionally single-owner and not public-safe.
Existing UUID folders are retained; owner/session metadata enforces isolation.
Old attachments without owner metadata are not accessible and expire normally.
Default quotas: 500 MiB per owner, 2 GiB total content, 256 MiB free disk reserve.
Quota checks and atomic writes are serialized in one process. Eight admitted
processing requests, two active processing slots. Downloads hold a cleanup
lease until the response completes. This does not pin attachments across the
whole downstream pipeline. Validation still reads one attachment into memory;
multipart spool space and metadata are not included in content quotas. This
is not distributed storage or a complete authentication system. Configure the
gateway before public deployment. Run `python -m pytest -q` for regression tests.
