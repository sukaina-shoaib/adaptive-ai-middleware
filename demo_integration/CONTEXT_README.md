# Askly same-chat context (demo integration)

This is an opt-in Kaggle integration, based on the existing teacher-demo
frontend. It does not replace the trained intent, spelling or prompt-engineering
models, or change the SDTC compression algorithms.

## Files

- `context_memory.py`: SQLite store, 6 recent exchanges, 8,000-token memory
  budget, source-paired retrieval, reuses stored SDTC document text. Long documents
  are selected as matching excerpts and up to three selected excerpts per turn
  are passed through the existing SDTC text endpoint.
- `orchestrator.py`: selects context before prompt engineering, saves turns.
- `gateway_api.py`: accepts a stable chat ID, keeps existing private access,
  removes that chat's stored context on deletion.
- `demo_pipeline.py`: sends the same selected sources to both comparison arms.
- `service_client.py`: calls the SDTC context rank and text endpoints.
- `sdtc_entrypoint.py`: adds a private rank endpoint using the existing MiniLM
  checkpoint. No retraining or change to compression.
- Frontend JS: supplies stable chat ID, reuses it when reopening history, and
  displays selected-context metrics separately from current SDTC metrics.

## Configuration

`ASKLY_CONTEXT_TOKENS=8000` and `ASKLY_CONTEXT_DB` (SQLite path).
The gateway needs `tiktoken` and its cl100k_base tokenizer assets.

SQLite memory persists across gateway restarts in the same Kaggle filesystem.
The application stores the complete successfully processed text exchanges and
readable document pairs. Recent exchanges are prioritized within the budget;
older sources are shortlisted by lexical relevance and ranked by MiniLM,
with explicit keyword fallback if ranking is unavailable. The full conversation
is not blindly injected on every request. Passage search is bounded (128
candidates); retrieval is best effort. Large-document excerpts retain their
original source positions. Previous binary images, audio and unsupported
attachments are not available as model-visible pixels/audio. OCR text remains
unverified. This is not an exact reproduction of a commercial chat memory system.

Only future processed turns populate the memory; old display-only histories
are not migrated. Deleting a conversation removes its context rows and the
existing frontend transcript, not the independent input/SDTC service archives.
Local SQLite is not encrypted by this integration; keep the private demo link
and avoid publishing personal documents.

Context metrics count selected JSON content using cl100k_base, not actual
provider token usage. Reused document savings are not new SDTC savings.
The budget is not the provider's complete context-window limit. Current
prompt, output allowance, preferences and new attachments can add more tokens.

Local offline regression tests exercised owner/chat isolation, persistent
follow-ups, six recent exchanges, old-source retrieval, matched comparison,
bounded excerpts, API requests/confirmation/status, deletion, current document
compression, routing and OCR handoff. Test adapters and a deterministic
test-only counter were used for memory tests. Live inference with the real
tokenizer and MiniLM is to be tested in Kaggle.
