# Askly integration - no RAG in Token Compression

The user-approved microservice order remains:

`Client -> API Gateway -> Input Processing -> Intent Detection -> Prompt Optimization -> Token Compression -> Model Routing -> Parallel Dispatch -> (existing optional RAG) -> Synthesize Answer -> Final View`

No changes to previously submitted UML diagrams are necessary. This microservice handles **only conversion and compression**. It does **not** select context, rank chunks, retrieve text, call a model, implement RAG or add a DB.

## Request/response contract

**Input from Input Processing / Prompt Optimization:** filename, original bytes (or text), optimized prompt as independent field in the caller. The layer does not alter the optimized prompt unless the caller explicitly submits that prompt as text.

**Call:** `POST http://127.0.0.1:8090/v1/compress/file` multipart with `file` and optional OCR flag.

**Use response fields:**
- `compressed_payload`: reversible `ADT1` dictionary representation, for storage or a decoder-aware service.
- `model_ready_markdown`: text for model-facing payload, with definitions included when they are efficient.
- `readable_markdown`: complete normalized extraction; use when the model cannot handle references.
- `adt`: counts, encoded size, compression method and exact reconstruction result.
- `warnings`: incomplete OCR / missing visual content warnings.

**Downstream:** Model Routing / Parallel Dispatch decides the provider and sends the **complete optimized instruction plus model-ready Markdown**. The model may need a provider-specific file-upload route for visual assets. Do not confuse `compressed_payload` with directly readable plain Markdown.

For diagrams and images, retain the original attachments and send them separately if the selected provider supports images. This microservice does not transform them into semantically equivalent compact images.

## Example Python integration

```python
import requests

with open('notes.pdf', 'rb') as handle:
    response = requests.post('http://127.0.0.1:8090/v1/compress/file',
                             files={'file': ('notes.pdf', handle, 'application/pdf')},
                             data={'ocr': 'false'}, timeout=90)
response.raise_for_status()
result = response.json()

model_context = result['model_ready_markdown']
model_prompt = 'Explain this document in simple language.'
# Pass model_prompt + model_context to the existing Model Routing service.
# This layer performs ZERO provider API calls.
```

## Security/production notes

Local demo stores payloads and originals in RAM, keeps at most 31 jobs, and discards jobs on restart. Set a memory quota, authenticate via API Gateway and configure persistent storage in another approved microservice if needed. Do not expose this dev API directly on the public internet.


## Safe downstream model handoff

Use `GET /v1/jobs/{job_id}/dispatch` to obtain decoded Markdown and individual image URLs. Do not send ADT1 reference tokens (such as `~0~`) directly to language models. See `SAFE_MODEL_HANDOFF.md`. Structural ADT savings are transport savings, not model-input savings unless the complete decoded text is also shorter.
