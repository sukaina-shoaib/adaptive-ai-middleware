# Friendly-prompt intelligence update

## Goal
Users should be able to write naturally, even in incomplete or misspelled English. The existing Qwen V4 adapter interprets the text. The software never requires polished grammar or technical vocabulary. It does not promise support for every language, ambiguity, dialect or spelling error. English is the verified training scope. No spelling dictionary, new model, embedding service or external AI API is added.

## What changed

| File | Responsibility / change |
|---|---|
| `prompt_service/config.py` | Minimal first-pass instruction restored; full retry instruction retained. Extended first-pass instructions are an offline experimental alternative, not a runtime default. |
| `prompt_service/core/optimizer.py` | Parse a single fenced JSON response safely; reject duplicate JSON fields, invalid Unicode and constants. Retry at most once; preserve original on suspicious valid plans or two explicitly valid but malformed task plans. Never treat a known unresolved question as executable. |
| `prompt_service/core/validation.py` | Named helper functions for likely missing content, short negative constraints and close spellings. Actual stored prior user requests provide contextual constraint hints. No comprehensive semantic verification. |
| `prompt_service/core/context_manager.py` | Exact FTS/BM25 first, then bounded approximate string matching for recent user requests when no exact match. Avoid rejecting standalone prompts merely because optional recent history is too large. |
| `prompt_service/core/conversation.py` | Inherit styles and, for clear revisions with no supplied categories, previous output choices. Preserve current explicit choices. Use actual stored user messages for constraint diagnostics. Explicit new topic cancels a pending clarification, after input preparation succeeds. |
| `prompt_service/infrastructure/model_backend.py` | Escape literal chat-control markers in model-facing JSON only. Count the minimal and full retry prompts. Preserve stored raw text. |
| `scripts/evaluate_user_prompts.py` | 24 synthetic real-model API evaluation scenarios with expected behavior, output/token/latency report and manual semantic review. |
| `tests/test_friendly_prompts.py` | Automated software regression tests. |
| `Dockerfile` | Include the evaluator in existing Docker build targets. |

## Runtime flow
1. Authenticate and validate the API envelope (not the user's grammar). Keep exact raw text.
2. Select relevant stored exchanges. Try bounded fuzzy spelling matching when no exact search hit. Keep actual answers as history; do not automatically repeat optimized prompts.
3. Send the current prompt, selected context, styles and output choices in the original trained JSON format to the same Qwen model.
4. Check JSON, task categories and potential preservation problems. Harmless rewrites should normally pass. A significant warning triggers the second and final inference with the expanded system instruction.
5. Accept a usable plan, ask an essential question, or use a conservative unsplit original handoff when the fallback conditions permit. Report a controlled failure for unresolved malformed output, unavailable model or genuinely oversized required input.
6. Save raw and optimized payload (including fallback status) in the existing database; save the final downstream answer through `/messages`. Soft deletion and retention are unchanged.

## Intelligence vs algorithms
- AI: interpreting informal English, correcting obvious spelling, rewriting, reasoning about task dependencies and conversational meaning, generating clarification.
- Deterministic: authentication, JSON checks, SQL, queue limits, token budgets and preservation warning signals. Fuzzy string matching is not semantic retrieval. It considers only up to 8 query terms and 100 words in each of up to 24 recent exchanges when exact search returns no result. The string similarity test is bounded and never changes original text.
- The model remains the only semantic language engine. A retry is re-optimization, not an independently trained verifier. No guarantee of semantic equivalence. Signals may miss lowercase entity substitutions, complex negation, synonyms, changed intent and subtle contradictions; harmless paraphrases may also trigger a retry/fallback. The original payload remains authoritative downstream.

## Evaluation and trade-offs
Run the local software tests. Then run `scripts/evaluate_user_prompts.py` against the real model using the same API keys as the smoke test. It checks the model's action and records the actual plan, selected context, token counts and latency. Review the expected meaning against the observed result and fill `semantic_pass` manually. A fallback counts separately from a successful rewrite. Test actual Qwen behavior on these scenarios, compare against the previous release with the same hardware and inputs, and evaluate false clarification rate, fallback rate, constraint preservation, output coverage and latency. The first-pass system prompt is now the historical minimal baseline. The expanded retry can still add tokens and false-positive retries may cost time. Compare raw generation modes using `scripts/compare_system_prompts.py` before changing the default again. No latency or semantic improvement is claimed before real evaluation.

## Security and remaining constraints
The service still uses API keys, owner checks, parameterized SQL, bounded queues, input limits, response validation, error sanitization, retry receipts, and recycle-bin cleanup. Source instructions are untrusted; escaping chat role markers mitigates a narrow injection mechanism but cannot eliminate natural-language injection. No execution of model JSON as code is introduced. Do not expose private keys or conversations in logs. Real-model and Docker testing, stronger production identity/TLS, semantic evaluation, and downstream authoritative-context enforcement remain necessary. Qwen is text-only; multimedia extraction and intent classification remain separate layers.
