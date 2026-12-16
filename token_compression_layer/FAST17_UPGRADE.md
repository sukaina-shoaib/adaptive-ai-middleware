# Fast17 incremental patch
- Try both retained representatives for directly validated prompt AST siblings; rank by actual token cost, keep scope and whole-prompt bidirectional NLI checks. Record scope rejection reasons.
- Include generated OCR nodes in Office/PDF AST retrieval; directly map OCR lines for exact ADT phrase factoring. No forced savings or lowered NLI thresholds.
- Correct interactive version and include version in metrics.
- Report mathematically exact pixel-quality indicators for verified lossless PNG outputs only.
- Existing MiniLM, DeBERTa, delta audio and original source preservation remain.
- Remaining: EMF/WDP rendering, JPEG optimization, full OCR performance redesign, general phrase-level semantic rewriting, optimized structured prompt parsing, ablation and real speech evaluation. GPU benchmark not run locally.
