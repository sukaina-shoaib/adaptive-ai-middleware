# Optional model-readable AST/ADT shared text

This release adds `GET /v1/jobs/{job_id}/model-references` and `GET /v1/jobs/{job_id}/dispatch?mode=references`. The compressor generates a glossary of repeated literals extracted by the original Tree/List/Map ADT codec, using human-readable `[n]` references. It verifies exact recovery through `decode_shared_text` and selects this view only when it saves *total* estimated/exact text tokens compared with safe model-ready. If there are no repetitions or no benefit, it returns the original safe model-ready text.

**Caution:** deterministic reconstruction does NOT prove that a language model will follow the glossary correctly. This mode is experimental and **not** the default for Model Routing. Measure task accuracy and provider-specific token usage before enabling it downstream. No AI models, RAG, or context selection run inside this service.

The default `?mode=safe` and `?mode=optimized`, image APIs, ZIP export, PDF, DOCX, PPTX and code processing remain unchanged.

Token counts use optional `tiktoken` (`cl100k_base`) when installed; otherwise they are word/punctuation estimates, not billed token counts. ZIP/file-size savings remain separate.
