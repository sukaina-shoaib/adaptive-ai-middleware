# Askly Model Routing handoff (safe default)

The compressed ADT1 representation is a **reversible storage/transport format**. It is not appropriate to send directly to an ordinary LLM: examples such as `~0~` are *opaque references* unless a deterministic decoder expands them. Asking a model to expand references is not reliable.

The new `GET /v1/jobs/{job_id}/dispatch` endpoint returns:

- `text`: ready-to-send decoded Markdown with safe generated-image syntax/path shortening, containing **no ADT1 references**.
- `images`: list of relative asset paths and HTTP endpoints for fetching their bytes; downstream routing must send image bytes through a provider-supported image mechanism, not a local path string.
- `token_count_exact` and `tokenizer`: tokenizer transparency.

Use `GET /v1/jobs/{job_id}/assets/{alias}` to retrieve each optimized image. The lightweight ZIP continues to package model-ready Markdown and images; the full ZIP includes original content and ADT1 recovery sources.

**Metrics:** Keep ADT1 transport reduction, decoded model-input token reduction, original file bytes, and complete ZIP bytes separate. AST/ADT factoring can reduce the transport representation without reducing model input tokens when decoded. This is not a bug; it is the distinction between lossless compression and language-model input.

**Important:** The endpoints are for local development. Before production, add authentication, job-specific access controls, rate limiting, retention limits and file-size limits.
