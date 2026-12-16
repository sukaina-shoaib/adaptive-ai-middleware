# Fast18 Integrated

Presentation: askly_layer/api.py (FastAPI), interactive_ui.py (Gradio).
Business: service.py, integration.py, prompt_ast.py, neural_factoring.py, AST/ADT modules.
Persistence: repository.py. Data: SQLite at ASKLY_DB_PATH (default data/compression.sqlite3).

POST /v1/compress/packet accepts the compression_input object itself, contract 3.0. Returns record_id, compression_input and per-unit metrics. Metadata, grouping, order and unknown fields are copied unchanged. Atomic or unspecified units only accept exact duplicate instruction deletion; non-atomic units use existing semantic compressor. No upstream service calls are required by SDTC; upstream must POST its packet. Actual upstream implementation has not been tested. Original request is stored; do not route it to a model as duplicate context. Route only the compressed unit prompts plus necessary metadata.

POST /v1/compress/file and /v1/compress/text store original bytes and compressed preservation ZIP plus metrics. Packet records store original and resulting JSON. Interactive runs persist too. Benchmark uses existing non-persistent service by default to avoid measuring database overhead. Database is local, not encrypted or authenticated; restrict access, configure retention and use a persistent volume in deployment. Kaggle working storage is temporary. No database download API is exposed.

Semantic pair validation stays at 0.95 entailment / 0.02 contradiction. Scope and full prompt validation use 0.90 entailment / 0.01 contradiction. Adjacent repeated lexical spans can be considered for subtree reduction, with neural validation; unique leaves protected. Trusted OCR subtree validation uses the affected line instead of the entire document (which may exceed model context). OCR adds bounded contrast/layout retry for low confidence and timeout. No guarantee of improved OCR accuracy or semantic compression on actual files. No new pretrained models or phrase replacement dictionary.

Run API: python -m uvicorn askly_layer.api:app --host 127.0.0.1 --port 8002
Run benchmark: python kaggle_fast18.py
Run interactive: python interactive_ui.py --share (use non-sensitive test data only).
