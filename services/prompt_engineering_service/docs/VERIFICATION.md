# Verification record — clean modular release

Source basis: original `FYP_prompt_engineering_service.zip`, then the API queue update, then the service hardening update. Existing model formatting, prompt engineering rules, token budgets, SQLite tables and API contract v1.0 retained. No adapter weights or training data packaged. Original 20 automated tests were ported to the new internal imports; five focused tests were added.

## Executed in the build environment

- Python 3.13.5, FastAPI 0.128.2, Pydantic 2.13.5, HTTPX 0.28.1.
- `python -m pytest -q`: **25 passed in 3.10 seconds** (last run). This includes regression, simulated 20/64 request bursts, queue timeout, per-identity capacity, isolation, persistent clarification, replay, database failure, request body protection, backend factory, stricter request/response schema, slow body timeout and dead-worker readiness tests.
- `python -m compileall -q app.py prompt_service tests setup_keys.py test_local_api.py`: passed.
- PyYAML parsed `compose.yaml`, `compose.cpu.yaml`, `compose.cuda.yaml`: passed syntax-level checks. This is not `docker compose config` or a Docker build.
- Started a real Uvicorn server on loopback in a subprocess, with temporary SQLite and test credentials. Executed the updated HTTPX smoke client against that server: passed session creation, 2 mock optimize calls, final-answer fixtures, follow-up context, and history retrieval. Temporary files were removed.
- Six diagrams generated as SVG/PNG; source DOT/Mermaid included. These describe the actual refactored implementation, not the future whole FYP.

## Not executed here

- Docker build and runtime: Docker CLI/daemon unavailable in the build environment.
- Actual Qwen CPU/CUDA inference, GPU access and speed, adapter/base weight loading, and live HTTP load tests with real Qwen.
- Docker volume persistence and Windows-specific filesystem/permission checks. Run the README commands.
- Formal security audit, dependency vulnerability scan, load across replicas, TLS, and production identity integration.

Earlier Kaggle notebook metrics remain historical model/engine results; they are not new measurements of this release. No claim of improved model semantics or faster inference from file restructuring. This release is a Docker-configured local development prototype, not a certified production deployment.

## Prompt storage update verification

- `python -m pytest -q`: **28 passed in 3.34 seconds**, including all 25 prior tests and three new prompt-storage test groups.
- Tested exact original prompt preservation, distinct simulated optimized payload storage without a receipt, persistence after reopening, final-answer recording, cancellation, owner isolation, session deletion, follow-up context exclusion, clarification and receipt removal.
- Tested migration of an existing database without the new column and repeated startup. Old records remain present and plans that were not stored remain null.
- Tests use mock model execution. No new Docker or real-model verification was performed.

## Recycle bin and readable database schema update

- Latest run: `python -m pytest -q -p no:cacheprovider`: **33 passed in 3.29 seconds** (28 prior tests, five new recycle/migration tests; tests asserting physical deletion now explicitly use permanent deletion).
- Verified soft deletion, repeated deletion preserving expiry, deleted-session access denial, owner-only list/restore/purge, restart persistence, restoration of original and optimized prompts and actual answers, cancellation of pending work, search removal and restoration, permanent removal of related rows, expiry isolation, startup purge, periodic cleanup task, legacy table/column migration with saved history and receipt, FTS and non-FTS search, repeated migration and foreign-key consistency.
- Python compilation and syntax parsing of all three Compose YAML files passed. Updated ER/class diagrams and added conversation recycle-bin state diagram in PNG/SVG/DOT.
- Model, inference settings and optimization API payload remain unchanged. Tests use simulated model execution. No Docker build or real Qwen inference was run for this update. No guarantee of forensic erasure or deletion from backups. Retention cleanup is performed only while the service is running or at its next startup.

## Friendly-prompt release verification

Source: `FYP_prompt_engineering_service_recycle_bin.zip`. Ran all 33 original tests before changing the project, then the complete suite after the update: **56 passed in 3.71 seconds** (23 additional test cases including parameterized cases). New tests exercise controlled informal/typo rewrites, direct and inherited negation conflicts, named/paired subject preservation, harmless paraphrases, latest revisions, fenced and duplicate JSON, malformed clarification, structural fallback, source-role marker escaping, typo-tolerant history search, cross-session isolation, large optional history, inherited preferences, switching topics, and evaluation-client behavior. These tests use fake/mock outputs and do not measure Qwen semantic accuracy.

Replayed the original and revised diagnostic rules against the saved `V4_validation.json`: 308 archived records, of which 285 generated a parseable `valid` status with nonempty tasks. Original review signals: 13/285 (4.56%); revised review signals: 21/285 (7.37%). This measures flag frequency, not precision, accuracy or actual runtime retry rate. Some flags are legitimate paraphrases. The revised system prompts have not been used to regenerate these archived outputs.

The new evaluator includes 24 synthetic cases; normalized exact raw-text comparison with `v4_combined_train.json` in `v4_final_dataset.zip` found zero exact matches. This does not establish absence of similar training examples or pretraining overlap. It has not run real inference here.

No model weights, new training, external AI calls or additional dependencies. Docker build/runtime, real model loading, quality with revised system prompts and real latency must still be tested on suitable hardware. Earlier V4 accuracy and latency measurements are historical, not results for the changed prompts.

## Minimal-first-pass and ablation release

All **61 software tests passed in 3.86 seconds**, including five added comparison tests. The tests exercise baseline selection, no-system formatting, equal experiment arms, structural scoring and blinded-review export using controlled responses, not actual Qwen inference. The 36 prompt texts have zero normalized exact matches (Unicode NFKC, case-folding and whitespace normalization) against `v4_english_only_dataset.zip` (827 combined examples), `v4_final_dataset.zip` (900), and `v4_english_source_enriched.zip` (812). Similar examples, earlier-stage fine-tuning and pretraining overlap are not ruled out. The real-model evaluator correctly fails early if the trained adapter files are absent. No new real inference results: the adapter, Transformers/PEFT dependencies and CUDA device are not available here. See `SYSTEM_PROMPT_ABLATION.md` and the archived historical metrics. All previous API, database and recovery features remain.

## Improved release candidate — December 1, 2026

Fresh extraction of the complete minimal ZIP: 61/61 original software tests passed (3.82 s). Final suite: **81 passed in 3.74 s**, 20 added cases (parameterized cases counted separately). All three audit failures reproduced as controlled model outputs now cause retry and unsplit original fallback when still unresolved. Additional cases check numerical operator/unit changes, exclusivity, acceptable paraphrases, correct retry, authenticated per-user rate limiting, recycle-bin/session quota, exchange preflight, backup reopening/no overwrite, and a deliberately stalled worker. Python compilation and YAML syntax parsing passed. No dependency installation from the new lock, Docker build, real-model inference, or vulnerability scan was performed. See `CHANGELOG.md` and the root README for retained limitations and configuration.

## Single-pass release candidate
Base: improved 81-test ZIP. The intervening auxiliary semantic-model calls and their 19 tests are superseded by this design. All 81 baseline cases plus 13 new cases passed: **94 passed in 3.98 seconds** (Python 3.13.5). Controlled backends verify first-pass, retry, failure, conflict, clarification, token preflight, history, replay, multi-task plans and branch conflict handling. No actual Qwen or Docker run.

## Simplified single-pass release

All 94 tests retained and passed (3.78 s on Python 3.13.5). Python compilation and YAML parsing passed. A local Uvicorn mock server started with temporary keys/database; the relocated HTTP smoke client passed session creation, optimization, answer storage, follow-up context selection and history retrieval. Both mock optimization requests reported one logical mock submission, with no actual Qwen inference. Setup, benchmark and backup module entry points were checked. Docker is unavailable here; no image build, container run, clean dependency installation or real GPU/CPU model test was performed. `pip check` was added to the image build; it has not been run inside that image. No trained model weights or private data included.
