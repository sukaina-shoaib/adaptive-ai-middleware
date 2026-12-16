# Askly AST/ADT Structural Enhancement

This is a revised version of the previously working Askly layer.

## What changed

- **Markdown image AST node optimization**: generated generic `![Embedded image](assets/a/12.png)` can be represented in model-ready Markdown as `![](assets/a/12.png)` while retaining images and canonical source. Only generated, generic labels are transformed; user-authored alt text is untouched.
- **Candidate search**: repeated list items and Markdown table rows explicitly participate in Tree/List/Map codec candidate generation. The codec still requires whole-payload savings and an exact `ADT1` round trip before accepting a candidate.
- **Output selection**: compare plain Markdown, its safe AST-optimized representation, ADT reference version, and its safe AST-optimized representation, including reference definitions. Select lowest actual measured estimated-token count, with byte count as a tie breaker.
- **Better reporting**: separate counts of generated image AST nodes optimized from ADT dictionary entries.

## Important limitations

A document containing few repeated phrases cannot be expected to achieve high *lossless* ADT dictionary compression. The compact canonical text still reconstructs the exact converted Markdown; model-ready Markdown can differ only in generic generated image alt text and/or explicit reference definitions. No AI model, RAG, or context selection is added. Image bytes are included in ZIP, not counted as text tokens. The original document may have formatting not represented in Markdown. Image ALT removal is a syntax-level optimization, not proof of semantic compression.

## Run

Extract into `G:\Askly_AST_ADT_Structural_Enhanced` and run `START_WINDOWS.cmd`. Open http://127.0.0.1:8090/.

## Testing

Run `python -m pytest -q` after installing requirements-dev.txt.
