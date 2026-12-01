# Prompt engineering architecture and design

Scope: **one independent service**, not a separate API for model inference. The eventual frontend and orchestrator are external clients, not implemented here. FastAPI's Swagger UI and `scripts/test_local_api.py` are development clients only. The service accepts text and textual source content, not raw multimedia. Qwen produces a task plan, not the user's final answer.

## Component responsibilities and dependency direction

![Component diagram](diagrams/components.svg)

- API package: transport, authentication, schema validation, request admission, HTTP error conversion. No SQL or neural network implementation in endpoint code.
- Core package: session lifecycle, context retrieval policy, prompt optimization, validation and handoff. It accepts a store, generator and token counter as dependencies rather than creating a model or database itself.
- Infrastructure package: SQLite repository, model backends and the shared model worker. This package hides implementation details behind method calls.
- `app.py` imports the application factory. The factory constructs one backend, one scheduler and one conversation engine during startup. `config.py` is the shared settings module. The factory is the composition root (where dependencies are assembled).
- No unnecessary interfaces for tiny pure functions. Runtime injection and Python's duck typing are sufficient for the current service. No dependency-injection framework is required.

## Patterns actually used

| Pattern/practice | Location | Why it is appropriate |
|---|---|---|
| Facade / application service | `ConversationEngine.handle()` | One operation coordinates context, optimization and storage. |
| Strategy | `MockModelBackend`, `QwenModelBackend` | Backends share `prepare`, `count`, `run_batch`, `clear_memory`; implementation can change without rewriting the optimizer. CPU and CUDA are configurations of the real strategy. |
| Simple factory | `create_model_backend()`, `create_app()` | Select and assemble dependencies in one place. Not the GoF Factory Method hierarchy. |
| Repository | `ConversationStore` | SQL is encapsulated behind storage methods; callers do not use raw SQL. |
| Producer-consumer | `BatchScheduler` | API/core requests produce work; one model worker consumes bounded batches. |
| Middleware | `RequestGuard` | Apply request bounds, deadlines and headers across endpoints. |
| Dependency injection | `ConversationEngine` and optimizer | Inject store/generator/token counter; substitute fakes in tests. |
| State-based lifecycle | `conversation_exchanges.exchange_status` | Explicit states and transition checks; not a GoF State class hierarchy. |

We did not introduce Singleton, Observer, or a class hierarchy solely to list patterns. One model is owned by the application lifespan, not a global Singleton. One process is required because queue counters and session locks are process-local.

## UML-style class diagram

![Class diagram](diagrams/classes.svg)

The class diagram is a deliberately simplified view of real classes and key methods; it is not a generated list of every implementation detail. Dashed arrows are dependencies and solid inheritance arrows connect backend strategies to their shared formatter.

## Request sequence

![Request sequence](diagrams/sequence.svg)

For a normal turn, the trusted caller creates a session once, calls `/optimize` using the same session ID, receives a v1.0 plan, and later records the actual answer via `/messages`. If the optimizer returns `ask_user`, the caller obtains a reply and calls `/clarify`. If `resubmit`, narrow the input/history instead of inventing data. An existing `awaiting_answer` exchange must be completed or cancelled before a new turn. `request_id` can replay an already committed optimization. Do not retry blindly after an unknown outcome.

## Conversation state

[Editable state diagram source](diagrams/states.dot)

Inference failures on a clarification preserve the prior pending state; the failed reply is recorded separately. Cancelling a stored exchange does not interrupt already running generation. The API refuses same-session operations while an inference is active or queued.

## Database ER diagram

![ER diagram](diagrams/database.svg)

SQLite contains `conversations`, `conversation_exchanges`, `request_replay_cache`, and optional FTS5 `conversation_search`. See [DATABASE.md](DATABASE.md) for every column and the physical-to-API name mapping. Original requests, accepted optimized plans and transcripts are retained separately. A unique partial index limits each session to one active exchange; foreign keys and transactions preserve consistency. Only active owned sessions can access history or Qwen. Soft deletion retains the exchange data while removing search entries and cancelling unfinished exchanges. Restore rebuilds search entries for completed exchanges; permanent deletion and expiry remove related records in a transaction. Retention cleanup runs at startup and every minute in the application lifespan. Receipt replay eligibility remains 24 hours, with up to 64 receipts per session. SQLite WAL improves read/write coexistence but has only one writer at a time; plaintext data and backups need appropriate access protections. Database schema upgrades preserve IDs and saved JSON; API v1.0 optimization fields are unchanged.

## Deployment

![Deployment diagram](diagrams/deployment.svg)

All three container build targets run the same service: mock (software only), cpu and cuda (real model). Only one target should run at once. Port 8000 is mapped to loopback; do not expose this prototype to the internet. Conversation data and the model cache use separate persistent Docker volumes. The local adapter is mounted read-only in real modes. A browser/test client is outside the container. Future Compose integration can use the service DNS name `prompt-engineering:8000` on an internal network, with user identity provided by the trusted caller. No database sharing or additional inference API is required.

## Naming convention

Use PEP 8 style: modules/functions/variables `snake_case` (`context_manager`, `record_answer`, `session_id`), classes `PascalCase` (`ConversationEngine`), constants `UPPER_CASE` (`MAX_INPUT_TOKENS`). Names indicate roles, not implementation abbreviations. SQL table/column names are snake_case. Keep public API field names and contract version 1.0 stable. A brief local variable such as `db` is acceptable where context is clear. Retain original trained prompt formatting and validated token field names rather than renaming data sent to Qwen.

## Trade-offs and limitations

- The first attempt uses the historically evaluated minimal system instruction. The expanded retry supports informal English, typos, greetings, essential-only clarification, recent user revisions and source-data boundaries. The former extended first-pass instruction is retained only for offline evaluation. Maximum two attempts remains unchanged. No additional semantic verifier, embedding model, training or quantization is introduced. Qwen can still misinterpret instructions. The original request is authoritative.
- Context uses lexical retrieval, recency and bounded fuzzy spelling matching, not perfect semantic retrieval. The 4096 input / 1024 generation limits and history budgets are unchanged. An oversized required context leads to resubmission, not silent truncation. An oversized optional latest exchange can be skipped for an apparently standalone request. Follow-up defaults are conditional on a retrieved reference.
- Bounded waits improve normal overload handling, but not infinite capacity. Deadline, full-queue and per-identity responses are deliberate. A generation that has already started cannot be forcibly stopped safely by the scheduler.
- Development keys identify individual test users. A trusted backend must authenticate real users, map conversations, and be the only holder of credentials for real integration. `/messages` must be called by a trusted client with the actual answer. Do not expose keys to the browser. TLS, credential rotation, authorization at the application level, privacy/retention and broader security review are still needed before public deployment.
- SQLite is appropriate for a single service replica. Multiple replicas require shared durable coordination and a server database or another design, not several workers sharing this lock pool.
- No measured speed improvement is claimed from reorganizing files. The service's previous model benchmarks remain notebook results, not container performance proof. The container must be tested on the destination hardware.

The conversation-level lifecycle is documented in [editable recycle-bin diagram](diagrams/recycle_bin.dot). This is separate from the exchange lifecycle state diagram.

See [Friendly prompt implementation](FRIENDLY_PROMPTS.md) for the new inference instructions, validation trade-offs and evaluation procedure.
