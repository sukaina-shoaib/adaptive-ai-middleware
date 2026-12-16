# Askly code + slides upgrade

## Code
- Python AST code compaction runs only when explicitly enabled in the form/API.
- `tokenize` detects comments; **any comment forces the original source to remain**. This preserves type comments and human annotations.
- Python AST is parsed, unparsed, and reparsed with equal AST structure before accepting changes.
- A token-count comparison must show a strict improvement (ties in tokens require fewer UTF-8 bytes).
- Even AST equivalence is not a guarantee of all runtime behavior (e.g., formatting-sensitive source inspection). Keep the original source in full ZIP.
- No extra AI models are used.

## Slides
- Grouped shape text/image traversal, speaker notes and simple chart series extraction when accessible.
- Markdown is **not** a visual recreation of PowerPoint: rich shapes, charts, animations, masters, typography, layouts and embedded objects may remain missing.
- Full ZIP includes the source presentation, and content audit warns about non-recoverable visual content.

## Other
- Existing JSON API, AST/ADT transport, exact decoded Markdown recovery, image delivery and UI kept.
- AST/ADT dictionary saves bytes/tokens in transport only; expanded model-ready Markdown costs are measured separately.
