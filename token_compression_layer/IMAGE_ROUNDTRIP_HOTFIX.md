# Image-reference round-trip hotfix

Fixes HTTP 500 caused by `AssertionError: Image references do not round-trip exactly` inside `CompressionService.compress_file`.

## Root cause
The old checker globally replaced strings such as `(assets/a/1.png)` with one original path. Different embedded images can have identical optimized bytes and legitimately share a single ZIP image alias. Also, user Markdown may already contain a string that resembles an alias. The previous global substitution could not distinguish these occurrences and falsely declared valid output unrecoverable.

## Fix
- `path_optimizer.image_link_sources`: records each image link target in appearance order, ignoring fenced code examples.
- `path_optimizer.restore_image_links`: validates every compact image link against an occurrence-specific source reference and restores exactly the corresponding original path.
- `_original_markdown_restored` now also verifies the ADT decoder reconstructs the optimized Markdown and the occurrence-based inverse recreates the canonical converted Markdown exactly.
- All ZIP exports include `payload/asset_reference_map.json` with the original link-target sequence and alias dictionary. The lightweight package still contains the model-ready text and deduplicated images.
- No extra AI model, RAG, context selection, OCR changes, or new preprocessing stage.

## Verify
Run `python -m pytest -q` from the project folder. The test suite has 40 passing tests, including collisions, already-short paths, fenced examples and tampered references.

## Windows update
Shut down the old FastAPI server with Ctrl+C; extract the new ZIP to a new folder and run `START_WINDOWS.cmd`. Avoid importing the previous folder's `askly_layer` package.

## Note
This fixes a validation bug. It does not claim higher token compression or preserve the full DOCX visual layout in the lightweight Markdown representation. Keep the full ZIP for the unchanged original document.
