# Verification of this release

Source: newly attached Askly_SDTC_Neural_AST_ADT_Experimental(2).zip.

Full local suite with cached cl100k_base tokenizer: **139 passed**, 2 warnings.
The neural unit tests use explicitly controlled embedding and NLI test doubles.
Actual checkpoints are not installed in the local validation environment.
The separate Kaggle benchmark uses real checkpoints and reports device, model
label mapping, positive/negative NLI, group counts and actual routed text.

Local exact BPE measurements (controlled repetitive fixtures):
- Generated 700-page Markdown, 1,400 eligible blocks: 16,800 -> 9,853 tokens,
  41.35% reduction by exact AST/ADT; factoring stage measured 303.32 ms.
- Generated 100-page soft-wrapped Markdown: 2,500 -> 1,454 tokens,
  41.84% reduction by exact line List/Map factoring; 11.34 ms.
- Repetitive native PDF fixture: 257 -> 113 tokens, 56.03% actual model-ready
  reduction, selected exact_ast_adt. Approximate total local runtime 0.48 s.
- A previously available mostly unique CV PDF: 593 -> 587 tokens, 1.01%
  from image-label/path presentation; no semantic compression claimed and
  checkpoint availability failure explicitly reported.

These are not metrics for the user's 327-page Software Project Management PDF
or 18-file dataset. Those files must be benchmarked in the user's Kaggle session.
Neither model-ready semantic equivalence nor provider answer accuracy is proven.
Exact canonical Markdown reconstruction and source file backup remain separate
from readable references, neural consolidation, image bytes and ZIP metrics.
No guaranteed lower bound on token savings is claimed.
