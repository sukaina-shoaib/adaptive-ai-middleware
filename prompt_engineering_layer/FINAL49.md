Final 4.9 experimental guidance update

Based on Final 4.8. Same adapter, API, schema, architecture and validation.
Changes: emphasize selected outputs in initial guidance, clarify adaptive prompt optimization and semantic grouping, focus repair on missing deliverables, and shorten repair system guidance by omitting the lengthy examples. No new production files or model weights. No guarantee of improved inference latency or semantic quality until GPU tests. Existing graph repair remains available. No hardcoded responses.
Run python -m pytest -q for software tests. Use the same Kaggle inference tests with PE_BENCHMARK=1 for uncached comparison. Inspect prompt quality, clarification and grouping manually.
