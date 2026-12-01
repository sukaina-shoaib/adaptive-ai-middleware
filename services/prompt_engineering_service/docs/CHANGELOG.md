# Current release changes

Base: FYP_prompt_engineering_single_pass.zip (82 files). This cleanup is organizational, not a new AI architecture.

- Consolidate authentication, HTTP request guard and rate limiter into `prompt_service/api/security.py`. No security behavior removed.
- Move setup, backup, smoke-test and evaluation utilities into `scripts/`; invoke with `python -m scripts.<name>` from the root. Update imports, tests, Docker copy paths and documentation.
- Remove duplicate PNGs and three extra rendered SVGs; preserve all eight editable diagram sources and five core SVGs. Combine the earlier upgrade guides into the current README and this change log. Keep API contract, database details, architecture, evaluation guide and historical evidence.
- Reduce excessive vertical whitespace in optimizer and extract branch-constraint checks into one named helper. Keep algorithm, model prompt, data format, database schema and output contract unchanged.
- Preserve all ten test files and 94 cases. Keep mock, CPU and CUDA targets, add `pip check` at image build time and an optional host port setting. No additional dependencies or design frameworks.

## Retained design and defaults

- Fine-tuned Qwen V4 LoRA loaded once in real mode; first-pass minimal prompt, at most one full-instruction recovery. No separate model-based validation or history ranking. Replays and rejected preflight can avoid inference. OOM batch recovery can cause extra physical attempts.
- Lexical FTS5/BM25, recency, bounded fuzzy context selection; no embedding model. Python checks JSON, output coverage, numbers, units, prohibitions and task branch conflicts. Heuristics cannot guarantee semantic equivalence; uncertain cases may retry or fall back.
- One worker, bounded admission/scheduler, request size and timeout, 120 authenticated requests/minute, 100 sessions/user, 1000 exchanges/session, 30-day recycle retention, 10-second scheduler shutdown wait (configurable). Active GPU work may not cancel immediately. Counts are not byte quotas.
- SQLite with ownership, parameterized queries, transaction and backup support. Plaintext database, local API keys and process-local admission are development choices, not production-grade security or multi-replica design.
- Layered architecture internally; independent microservice over HTTP/JSON externally. Factory, backend strategy, repository, application-service/facade, producer-consumer and dependency injection are useful existing patterns; no additional patterns forced.

## Verification boundaries

Software regression and live mock HTTP checks are not real Qwen inference. Docker build/runtime, dependency resolution in clean images, vulnerability scanning, Windows portability, actual hardware latency and downstream contract integration must still be tested. Keep adapter/base-model revision and dependencies consistent with training. See README for deployment steps and VERIFICATION.md for historical measurements.
