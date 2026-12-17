# Askly V9.9 — setup and verification

## Source files

The source revision corresponds to the V9.9 Kaggle experiment.

- `token_compression_layer/askly_layer/tree99.py`: document AST and exact source spans.
- `token_compression_layer/askly_layer/packet_ast_v99.py`: semantic candidate retrieval, NLI guards, reversible phrase factoring and separate packet metrics.
- `token_compression_layer/askly_layer/integration.py`: packet API business adapter.
- `token_compression_layer/askly_layer/ocr_quality.py` and `extractors.py`: bounded recognition retries and improved scanned PDF rendering.
- `api_gateway/pipeline_bridge.py` and `context_guard.py`: selected-context handoff, extraction fallback, follow-ups and dispatch.
- `frontend/app.js`: attachment handling, response rendering and compression analytics.
- `parallel_dispatch_layer/model_adapters.py` and `dispatcher.py`: provider retry/fallback and HTTP error diagnostics.

## Prerequisites

Use the original Askly model assets and verified Intent Detection ONNX/joblib weights, original English dependency parser, original trained Qwen adapter and base checkpoint `Qwen/Qwen3-4B`. Restore the missing large assets from the authorized training export; do not replace them with arbitrary pretrained models. The original Intent Detection asset manifest and adapter checksum remain in the repository. The two SDTC checkpoints are `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/nli-deberta-v3-small`. Cache them before an offline run. Tesseract is required for scanned PDF and image OCR.

Use separate Python environments for the core, intent, prompt-engineering and SDTC services, following their requirements files, because model and framework versions can conflict. For the core environment also install the Context Manager V8 requirements, English spaCy parser and NLTK WordNet. For SDTC install both `requirements.txt` and `requirements-neural.txt` and the Tesseract executable. GPU memory must be sufficient for the selected PE backend (FP16 or supported 4-bit mode).

## Configuration

Set private credentials through environment variables rather than committing them:

- `ASKLY_SERVICE_KEY` and `PE_SERVICE_KEY` for internal services.
- `GROQ_API_KEY`, `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` for the output types you intend to test.
- `ASKLY_CONTEXT_V8=1`, `ASKLY_V8_CONTEXT_BUDGET=2000` for the integrated context selector.
- `ASKLY_REPO_ROOT` points to the repo root; `ASKLY_CONTEXT_DB`, `ASKLY_CHAT_DB`, `ASKLY_STORAGE` point to writable private runtime locations.
- `INPUT_URL=http://127.0.0.1:8000`, `INTENT_URL=http://127.0.0.1:8001`, `PE_URL=http://127.0.0.1:8080`, `ASKLY_INPUT_URL=http://127.0.0.1:8000`.
- `ASKLY_UI_PASSWORD` (at least 12 characters) protects the demo by default. For local, synthetic-data-only testing, set `ASKLY_DEMO_NO_AUTH=1` to open the frontend directly. Never expose the unauthenticated demo publicly or use sensitive uploads in that mode.

## Launch order

In separate terminals with the correct environment activated, from the stated working directories, run:

| Working directory | Command |
|---|---|
| `input_processing_layer` | `python -m uvicorn main:app --host 127.0.0.1 --port 8000` |
| `intent_detection_layer` | `python -m uvicorn application_layer.main:app --host 127.0.0.1 --port 8001` |
| `prompt_engineering_layer` | `python main.py` |
| `token_compression_layer` | `python -m uvicorn askly_layer.api:app --host 127.0.0.1 --port 8002` |
| repository root | `python -m uvicorn model_routing_layer.api:app --host 127.0.0.1 --port 8003` |
| repository root | `python -m uvicorn parallel_dispatch_layer.api:app --host 127.0.0.1 --port 8004` |
| `api_gateway` | `python -m uvicorn pipeline_bridge:app --host 127.0.0.1 --port 8090` |

Wait for model loading before starting the gateway. Open `http://127.0.0.1:8090/` (not `/docs`). If you use a remote notebook, use an authenticated tunnel and keep downstream ports private.

## Verification

From the token compression directory with its environment activated:

```bash
PYTHONPATH=. python tests/test_v99_structural_packet.py
```

This regression script checks source-mapped AST counts, exact reconstruction, guarded sentence transformations, reversible phrase references and packet accounting with simulated neural outputs. It is not a trained-model accuracy benchmark. Real inference must be tested with the approved MiniLM and DeBERTa weights. For end-to-end smoke tests, use synthetic pasted text and native/scanned PDF/PPTX files, verify document selection on a new attachment, then inspect the prompt/source counts and compression audit. Both semantic and reversible gains are reported separately from layout and JSON changes; a zero content reduction remains a valid result when preservation checks reject candidates.
