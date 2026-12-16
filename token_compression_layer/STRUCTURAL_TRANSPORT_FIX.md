# Askly structural transport fix

## What was actually changed

1. New `askly_layer/transport.py`: exactly reversible binary document transport.
2. Compares `gzip(canonical Markdown)` with `gzip(AST/ADT dictionary)` and chooses whichever is **smaller**. It does not falsely credit gzip savings to AST/ADT.
3. New `GET /v1/jobs/{job_id}/structural-transport` API and download button.
4. Adds a lossless structural transport to both export ZIP types and reports actual bytes, bytes saved, and whether ADT factoring beat gzip alone.
5. Model Routing still receives **decoded Markdown**, never opaque `.askly` bytes or `~0~` references.
6. Preserves images and existing reversible links, PDF/DOCX/PPTX processing, and no model inference.

## Fundamental limit

A mostly unique technical paragraph cannot be guaranteed to require fewer AI text tokens unless wording changes or content is removed. The `.askly` transport is meant for **bytes saved in transit/storage**; downstream decoding restores the full text and therefore does not lower model-input tokens.

## Decoding

```python
from askly_layer.transport import decode_transport
markdown = decode_transport(open('document.askly', 'rb').read())
```

The transport will often use `gzip_markdown`, not the ADT map, because standard DEFLATE compression may outperform structural dictionaries. **Do not present the transport ratio as an AST-only token reduction**.
