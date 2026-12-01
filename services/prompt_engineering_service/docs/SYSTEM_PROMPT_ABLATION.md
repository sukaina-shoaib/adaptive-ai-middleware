# Does the fine-tuned model learn the task itself?

## Current decision (provisional)

Use `Optimize prompts. Return JSON.` for the first attempt. Retain the existing expanded retry only when needed. Keep the previous extended first-pass text as an experimental constant. This restores the original minimal baseline without removing history, validation, error recovery, authentication, storage, recycling, or API features.

The earlier archived V4 experiment had 51 prompts per arm. Its recorded results are in `historical_ablation_metrics.csv`. Minimal versus full saved 29 input tokens on average (25.42%); minimal versus no system had conflict recall 100% versus 60%. Those are historical measurements, not results for the new 36 cases. No-system still receives the structured user JSON, output types and styles; it is not an unconstrained chat test. The experiment isolates sensitivity to the system message, not the incremental causal effect of fine-tuning versus the base model.

## What the new experiment controls

- Same existing V4 adapter and base model, FP32, greedy decoding, output cap 1024, one request at a time.
- 36 synthetic cases (24 from the prior friendly evaluation plus 12 additional cases), with fixed context, output categories and styles. Includes informal English, typos, greetings, everyday tasks, restrictions, charts, missing information, conflicting constraints, and follow-ups. Expected statuses are a predeclared rubric, not model-provided labels.
- Three arms: **none** (no system role at all, matching archived Qwen ChatML), **minimal**, **extended** (the immediately preceding friendly release's first-pass instruction). The historical full instruction is not identical to the current extended arm.
- Rotate arm order by case; one excluded warmup. No retries or original fallback in this raw-generation experiment; otherwise the recovery logic could hide model errors. Fixed context tests contextual understanding, not the quality of retrieval or the intent classifier. Use `scripts/evaluate_user_prompts.py` afterwards for those API behaviors.
- Do not train on these cases or use these results to claim performance on unrelated languages or all users. Two conflict examples are too few for robust recall estimates; the study is a small diagnostic comparison, not an independent final benchmark. Zero normalized exact prompt matches against the three available V4 combined datasets (827, 900 and 812 examples); this does not rule out paraphrases or overlap with prior-stage fine-tuning or pretraining.

## How to run (university PC)

Keep the existing adapter folder. Stop the API first to avoid loading two copies of Qwen. With your existing environment and compatible GPU:

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_system_prompts --mode cuda --limit 5 --output-dir ablation_smoke
.\.venv\Scripts\python.exe -m scripts.compare_system_prompts --mode cuda
```

If a suitable PC has adequate RAM but no GPU, use `--mode cpu`. Do not use mock. Use a new `--output-dir` for each run. Model loading needs the same base model cache or authorized download as the existing real service. The script refuses to start without the adapter files; it does not create artificial scores. Install the project's existing model dependencies according to README if needed.

### Docker alternative

Stop the current service first. Build the existing CUDA target. Run a one-off container with a writable output mount; this does not require API keys or start Uvicorn. In PowerShell from the project root:

```powershell
docker compose -f compose.yaml -f compose.cuda.yaml down
docker compose -f compose.yaml -f compose.cuda.yaml build
New-Item -ItemType Directory -Force results | Out-Null
docker compose -f compose.yaml -f compose.cuda.yaml run --rm --no-deps -v "${PWD}/results:/results" prompt-engineering python -m scripts.compare_system_prompts --mode cuda --output-dir /results/ablation
```

This requires working GPU reservation and writable bind-mount permissions for the non-root container user. Use a new subdirectory name on a repeat run. For CPU substitute `compose.cpu.yaml` and `--mode cpu`. Docker build and inference have not been verified here.

## Results and human review

`raw_results.jsonl` includes the actual input, model output, arm, errors and timing per case. `automatic_summary.csv` gives counts for JSON/schema validity, expected status, usable action, unnecessary and missed questions, tokens and latency. Average generation time excludes generation failures; inspect error counts before comparing averages. `blind_review.csv` shuffles outputs and omits the instruction mode. Review without opening raw results or the mode key first.

For each review row, mark `semantic_pass` as `pass` or `fail`. A pass preserves the user's meaning, constraints, facts, requested categories, style and dependency grouping; an appropriate clarification must ask for the essential missing or conflicting information. Invalid JSON/schema or execution failure is a fail. A harmless paraphrase is not a fail. Write the reason for failures in `review_notes`. Do not score wording similarity to the example. For ambiguous rubrics, record uncertainty and resolve it consistently across all three arms before scoring. Prefer two independent reviewers where possible.

After completing review:

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_system_prompts --summarize-review
```

For other run folders add `--output-dir <folder>`. `reviewed_summary.csv` reports semantic passes and leaves the rate blank until every output in that arm has been reviewed. Do not enter artificial review scores.

## Selection criteria (decide before viewing results)

Prefer the shortest instruction that meets the quality target, not automatically the one with the fewest tokens. Compare paired cases and inspect all meaningful failures, especially missed conflicts, changed constraints, incorrect factual additions and unnecessary clarification. If minimal and extended have comparable semantic performance, keep minimal. If extended materially improves critical behavior, measure the extra token/latency cost before considering a change. If all arms systematically fail on natural user requests, document the limitation; improved representative training data may be needed in a future iteration, not more hardcoded keyword rules. Do not retrain using this evaluation set.

The current decision is provisional: no new real Qwen run was possible in this environment (adapter weights and model libraries unavailable; no CUDA device). The previous software checks do not establish the new semantic accuracy. No new runtime model/API/dependency, schema or database changes.
