# Improvement notes

- Replaced fixed 4/6/9/12-word phrase sampling with dynamic multi-scale exact repeated-span detection.
- Extended repeated line-sequence discovery (2/3/4/6/8 lines) and paragraph candidates.
- Greedily re-evaluates full dictionary and actual counted payload with overlap-aware updates. Decoder validates every accepted step.
- Retains a bounded deterministic candidate pool and exact reconstruction fallback.
- Correctly reports `model_ready_text_tokens`, `model_ready_token_reduction_percent` and `model_ready_bytes` separately from ADT bytes/tokens.
- Adds `compact.adt.gz` for transfer/storage only; explicitly not a directly usable model prompt.
- No prompt rewriting, no model inference, no RAG and no context selection.
- Original source files remain within exported ZIP.

## Current limitation
Even with stronger Tree/Map/List factoring, a largely unique long document may have little repeated exact content. A short readable model input cannot be guaranteed without changing or selecting content; that is outside this layer's current strict-preservation guarantee.
