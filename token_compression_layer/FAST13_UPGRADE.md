# Fast13 — prompt AST improvement, with Fast12 documents/audio retained

The original prompt benchmark used document paragraph nodes. Fast13 adds a
dedicated prompt mode which refines plain CommonMark paragraphs into ordered
sentence/instruction source spans (AST); maps candidates by structural scope
and protected technical facts (ADT). MiniLM retrieves similar instructions,
DeBERTa checks both entailment directions on direct sibling pairs, the full
affected paragraph, and the complete original vs compressed prompt (no model
truncation). Only net token wins are selected; failed validation, model
unavailability or overflow falls back to the original or AST-equivalent
layout normalization. No hardcoded linguistic replacements or synonyms.
Code, rich Markdown, quoted text, labelled fields and list items are protected
from semantic deletion. Generic document processing is unchanged.

When all top-level plain paragraphs end in the same complete instruction,
Fast13 may lift that original sentence into a common leading instruction.
All scoped comparisons and the full prompt must pass bidirectional NLI.
This is an AST/ADT subtree transformation, not a glossary or paraphrase
generator. Otherwise repeated instructions in separate scopes are retained.
No shared labels are emitted by the default prompt path. Semantic equivalence
is probabilistic, not proven; canonical original is always available.

## Use
- Text API /v1/compress/fast/text or /v1/compress/text defaults to prompt mode
  (set prompt=false to request the previous ordinary text/document route).
- Python: CompressionService(profile='fast').compress_prompt(text).
- File API: multipart prompt=true for TXT/MD/Markdown; normal documents do
  not automatically become prompts.
- CLI benchmark: --prompt-file PATH (repeatable), --prompt-root DIRECTORY.
  Ordinary --file inputs retain their document mode. Use explicit prompt flags
  for correct evaluation. Optimized prompts from Qwen can use the same API;
  no generative model is introduced into SDTC. This validates compression
  against its input, not whether an earlier optimizer preserved the original
  user request (pass both prompts to the upstream validation stage if needed).

## Other changes
- OCR worker scheduling no longer waits on an older slow task when another
  has completed. Source order is preserved via reserved AST nodes.
- PDF drawing count is reused in the audit if extraction obtained it
  successfully. No OCR coverage or original asset bytes are intentionally
  dropped. Fast12 WAV delta encoding remains intact.
- No guaranteed 10-second processing or minimum reduction; real model scores,
  time and prompt results must be measured again on Kaggle.
- New diagnostics: prompt_mode, eligible_ast_blocks, embedded_unique_blocks,
  nli_pairs_checked, validated_pairs, prompt_context_pairs_checked,
  prompt_pruned_instructions, ast_adt_routed_tokens_saved.

Upstream validation endpoint (when both prompts are available):
POST /v1/validate-optimized-prompt with JSON original_prompt and
optimized_prompt. Returns selected_prompt (original on rejection) and
validation evidence from protected fact checks, MiniLM and bidirectional
DeBERTa. Send selected_prompt to the prompt compression endpoint next.

Development verification: 183 tests passed, including Fast12 audio tests,
source-order OCR tests, direct instruction pruning and context/whole-prompt
rollback, common-subtree lift, protected facts and upstream prompt validation.
Neural-path unit tests use controlled model doubles. Actual MiniLM/DeBERTa
acceptance rates and document runtimes must be measured on Kaggle.
