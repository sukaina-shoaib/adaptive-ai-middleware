# Database guide — readable names

One SQLite file, `data/prompt_engineering.db`. Four logical tables (FTS5 also creates internal index tables). One user may own multiple conversations. One conversation may contain many exchanges and cached requests.

## conversations

| Column | Meaning |
|---|---|
| session_id (PK) | Unique conversation identifier |
| user_id | Authenticated owner |
| created_at | When conversation began |
| updated_at | Last modification |
| deleted_at | When moved to recycle bin; NULL means active |
| purge_after | Deadline for permanent deletion; NULL means active |

## conversation_exchanges

| Column | Meaning |
|---|---|
| exchange_id (PK) | Unique request/answer exchange identifier |
| session_id (FK) | Which conversation owns this exchange |
| original_request | JSON: original user prompt (`raw`), output types, styles, context, source text |
| optimized_prompt_data | JSON: accepted optimized task plan (`tasks[*].optimized_prompt`), or NULL |
| conversation_messages | JSON list of original user messages, clarifications, actual assistant answer |
| exchange_status | clarification, awaiting_answer, complete, failed, cancelled |
| created_at | When exchange began |
| updated_at | Last change |

Actual answer is saved through `/messages`. The model-generated optimized plan is NOT the answer. Multiple optimized tasks can exist in one exchange; storing structured JSON preserves grouping. History selection uses original messages and actual answers, not the additional optimized plan.

## conversation_search (optional FTS5)

| Column | Meaning |
|---|---|
| rowid | Reference to exchange_id (logical link, not a declared FK) |
| searchable_text | Searchable transcript of a completed active exchange |

## request_replay_cache

| Column | Meaning |
|---|---|
| session_id (PK part, FK) | Conversation that owns this request |
| request_id (PK part) | Client's unique retry ID within conversation |
| request_hash | Fingerprint of original input to detect changed retries |
| saved_response | JSON response saved for replay |
| created_at | Unix timestamp for cache expiration |

## Legacy names and stable API fields

Physical table names migrated: sessions → conversations, exchanges → conversation_exchanges, history_search → conversation_search (rebuilt), request_receipts → request_replay_cache.

| Previous physical column / public field | New physical column |
|---|---|
| id | exchange_id |
| original | original_request |
| optimized_payload | optimized_prompt_data |
| transcript | conversation_messages |
| state | exchange_status |
| body (FTS) | searchable_text |
| fingerprint | request_hash |
| response (receipt) | saved_response |

Existing API fields stay unchanged. No duplicate deleted table is required. Deleted sessions are marked in conversations, unavailable to normal operations, and purged with related rows after expiry. The recycle bin lists session metadata; restore to view history. Back up before upgrading and restore the pre-upgrade backup if rolling back. Hard deletion removes live logical records, not every historical copy or backup.
