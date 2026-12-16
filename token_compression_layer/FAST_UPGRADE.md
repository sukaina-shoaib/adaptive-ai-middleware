# Askly SDTC Fast10

This is the incremental upgrade to the phrase-optimized version (user's Kaggle benchmark: 105,836 → 93,673 = 11.49% across 18 files, 215.717 s total; 14/18 completed within 10 s). The source documents, all original assets, canonical Markdown and model-ready text are different artifacts.

## Profiles

- Fast: default Kaggle benchmark and web UI. Python service: `CompressionService(profile="fast")`. Parallel Tesseract tasks (at most eight workers, ordered results, one native OCR thread per task), avoid lossless PNG re-encoding, batched exact ADT verification, memoized diagnostics, compact optional layout search, up to 384 eligible unique MiniLM embeddings and 48 bidirectional DeBERTa candidate comparisons per document, adaptive phrase-group budget up to 400 with dynamic one-token labels, optional candidate for lexically identical Python whitespace compaction. Every exact phrase candidate includes glossary cost and must decode exactly. No new neural models, no hardcoded linguistic replacement.
- Full: `CompressionService(profile="full")` (legacy Python API default), or `kaggle_benchmark.py --profile full` (prior more extensive optimization, original image optimization and sequential OCR). Existing synchronous HTTP endpoints retained. Fast service is used by browser upload and text compression. Both profiles preserve canonical converted Markdown and original source.
- Fast does not reduce OCR coverage below the existing conversion limits (e.g. existing frame and pixel limits), but OCR recognition is still unverified. Image-byte optimization is intentionally deferred in fast mode; original asset bytes are preserved.
- Fast uses a smaller neural inference budget, so it may miss semantic matches that full mode could find. The models still run by default when there are eligible pairs and the dependencies/checkpoints are available. Runtime and token reductions depend on source content.
- Python AST and all lexical tokens (including comments and literal strings) must match before any whitespace-only model-ready candidate is used; actual BPE count must improve. This is not proof of identical runtime behavior for programs that inspect their own source.
- Canonical Markdown reconstruction is not proof that the source document layout or OCR transcription is perfect. Exact glossary expansion is not proof of downstream LLM comprehension. NLI-based semantic equivalence is an approximation. Canonical routing remains available.

## 10-second target versus API deadline

`POST /v1/compress/fast/file` or `POST /v1/compress/fast/text` waits up to 8 seconds after receiving the request body. If the background result is not finished, the API returns HTTP 202 with a processing state and request ID. No partial model-ready text is presented as complete. Poll `GET /v1/requests/{request_id}`. The web UI polls automatically and displays actual elapsed time. This is a bounded *wait*, not a guarantee of full processing in ten seconds. Server scheduling, request uploads and response transmission can add latency. Large scanned files, cold checkpoint downloads, CPU OCR, and ZIP generation can legitimately exceed the target. The queue is bounded to six pending/running jobs.
    
The benchmark measures completed processing, including file read, OCR, conversion, asset handling, canonical codec, model-ready generation, summary and routing audit. Each file's `within_target` is computed against its actual measured duration. Warm-up is reported separately; ZIP creation, benchmark file writes and data upload are excluded. No partial file is counted as complete.

## Kaggle

See KAGGLE_FAST_RUN.md. Use the same 18 inputs as the prior benchmark, OCR on, and the same tokenizer. Do not reuse an old benchmark result directory. Save the result ZIP so you can review it after the session.
