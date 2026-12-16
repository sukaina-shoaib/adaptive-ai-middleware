# Model-readable Markdown optimizer (two separate modes)

Askly now exposes two compatible outputs:

1. Exact, reversible Tree/Map/List ADT transport. The canonical Markdown is always recovered byte-for-byte. This is for storage/transport, not a claim about model tokens.
2. Optional optimized model-readable Markdown. The `readable_optimizer.py` module tests 32 candidate combinations of structural Markdown presentation: generated image-alt tags, repeated blank lines, plain heading labels, pipe-table presentation, and `text` fence syntax. It selects the lowest token estimate including the full resulting text and never changes code-fence content, factual words, or numbers. The readable mode is not identical to the original Markdown markup and should not be described as byte-for-byte reversible.

Compatibility: `/v1/jobs/{id}/model-ready` and `/v1/jobs/{id}/dispatch` preserve the old safe output by default. `/v1/jobs/{id}/dispatch?mode=optimized` opts into readable compaction. `/v1/jobs/{id}/model-optimized` is the new optional output. The UI shows both separately.

All image references still point to optimized assets in the ZIP. No model, RAG, context selection, or model-limit chunking is used in this module.

Important: This optimizer only compacts presentation and does not summarize unique paragraphs or use an AI model. A document with little removable Markdown syntax may still show 0% token reduction. Results use a word/punctuation estimate unless tiktoken is installed and its cl100k_base encoding is available. Real provider billing may differ.
