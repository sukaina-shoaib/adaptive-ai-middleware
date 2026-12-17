# Askly — Adaptive AI Middleware

Askly is a final-year project proof of concept for intelligent prompt optimization, context-aware token compression and multi-model response generation. The V9.9 revision integrates the actual source code, not a notebook-only patch.

## Architecture

The frontend communicates with the API gateway. The gateway coordinates the independent, loopback-only services:

| Service | Directory | Port |
|---|---|---:|
| Input Processing | `input_processing_layer` | 8000 |
| Intent Detection | `intent_detection_layer` | 8001 |
| Context Manager V8 | `api_gateway/context_manager_v8` | Gateway |
| Prompt Engineering (trained Qwen adapter) | `prompt_engineering_layer` | 8080 |
| SDTC (AST/ADT compression) | `token_compression_layer` | 8002 |
| Model Routing | `model_routing_layer` | 8003 |
| Parallel Dispatch | `parallel_dispatch_layer` | 8004 |
| API Gateway + Web Frontend | `api_gateway`, `frontend` | 8090 |

The implementation retains the layered service boundaries. The gateway selects context before prompt optimization, hands the selected source to SDTC, and dispatches the resulting compressed packet without appending the uncompressed context again.

## V9.9 changes

- Hierarchical, source-mapped AST for pasted text and extracted documents (sections, paragraphs, list items, complete sentences, word spans).
- ADT-based repeated-phrase factoring using reversible references; MiniLM and DeBERTa validate eligible semantic sentence edits. No arbitrary word deletion.
- Native extraction with existing Tesseract OCR fallback for supported documents; confidence-aware image retries.
- Current uploads replace failed attachments during clarification, and conversation history is maintained within the chat.
- Frontend displays optimized prompts, SDTC output, token and byte counts, AST statistics and separate semantic, reversible, layout and JSON savings.
- Provider error reporting and bounded Gemini fallback.

See [setup and testing](docs/ASKLY_V9_9.md) for the execution commands, prerequisites and test limitations.

## Project status

V9.9 is an experimental integrated POC. Compression is accepted only when the measured cost decreases and the configured checks pass; non-redundant content may remain unchanged. Semantic validation is probabilistic, and token counts are not provider billing estimates. The source code and local regression checks are available for inspection; full GPU inference and OCR/provider integration require the original model assets and service credentials.

Do not commit credentials, private uploaded documents, runtime logs, model-cache files or chat databases.
