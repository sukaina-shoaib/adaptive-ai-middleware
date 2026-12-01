# FYP — Prompt Engineering Service

One independent Python/FastAPI service for the Adaptive AI Middleware FYP. It receives text, intent/output types, styles and optional textual sources, retrieves relevant conversation history, uses the existing Qwen V4 LoRA model to optimize and group tasks, validates the result and returns a versioned JSON plan. It does not generate the final answer or implement raw multimedia extraction, routing or token compression.

**One loaded model, one normal generation, at most one conditional recovery generation.** No extra AI models or dependencies. The mock backend echoes prompts for software testing; it is not AI inference. See [architecture](docs/ARCHITECTURE.md), [API contract](API_CONTRACT.md), [database](docs/DATABASE.md) and [change log](docs/CHANGELOG.md).

## 1. Project structure

```text
prompt_engineering_service/
  app.py                        # Entry point
  prompt_service/
    config.py                   # Settings and model input limits
    api/                        # HTTP routes, schemas, errors, security, admission
    core/                       # Conversation, context, optimization, validation
    infrastructure/             # SQLite, model backend, scheduler
  scripts/                      # Optional setup, backup, smoke test and evaluation
  tests/                        # All 94 regression cases
  docs/                         # Engineering notes and editable diagrams
  data/                         # Private local database/key hashes (not bundled)
  models/                       # Existing V4 adapter goes here (not bundled)
  Dockerfile                    # Mock, CPU and CUDA build targets
  compose.yaml                  # Default mock service
  compose.cpu.yaml              # CPU override
  compose.cuda.yaml             # NVIDIA GPU override
  requirements*.txt             # Lightweight and real-model dependencies
```

Run commands from the folder containing `app.py` and `compose.yaml`. Use the new package commands `python -m scripts.setup_keys` etc., not the old root-level script names. Do not overwrite an old installation in place: extract to a fresh directory. Keep the old database, key file and adapter privately backed up if you need them. No migration is necessary for the API or database schema from the single-pass release. The default Docker volume starts fresh unless you deliberately reuse an existing Compose project.

## 2. Test now: Windows laptop, no capable GPU needed

A CPU is the processor in your computer; you do not need a dedicated GPU for mock mode. Mock mode never imports or loads Qwen, PyTorch, Transformers or PEFT. Docker itself still needs a supported OS, virtualization and enough free RAM/disk. If the laptop cannot comfortably run Docker Desktop, run the local mock tests below and use Docker at university instead.

Install/start Docker Desktop for Windows (Linux containers, WSL 2 backend) if needed. Check [official Windows requirements](https://docs.docker.com/desktop/setup/install/windows-install/) and your institution's permission/license terms. Do not install NVIDIA/CUDA tools for mock mode.

In PowerShell:

```powershell
docker version
docker compose version
docker compose config
docker compose build
docker compose run --rm --no-deps prompt-engineering python -m scripts.setup_keys
docker compose up -d
docker compose ps
```

Keep the generated Alice/Bob API keys privately; only their digests are stored in the named volume. If the command reports existing keys, use the keys already generated for that volume. Do not commit or share keys. The first image build requires internet access to pull the base image and dependencies.

Open http://127.0.0.1:8000/health (expect `status: ready`, `mode: mock`) and http://127.0.0.1:8000/docs. In Swagger, choose Authorize, enter Alice's key (no `Bearer` prefix), call `POST /sessions` and copy `session_id`. Then call `POST /optimize`, for example:

```json
{"session_id":"PASTE_SESSION_ID","prompt":"Explain queues in easy words.","output_types":["text"]}
```

In mock mode expect an original-authority handoff, not an AI rewrite. For a live HTTP smoke test and regression tests:

```powershell
docker compose exec prompt-engineering python -m scripts.test_local_api
docker compose exec prompt-engineering python -m pytest -q -p no:cacheprovider
```

Enter the same API key when requested. Tests use temporary databases, not your real session data. Use `docker compose logs --tail=100 prompt-engineering` if startup fails. If port 8000 is occupied, either stop the old service or set `$env:FYP_HOST_PORT = "8001"` before `docker compose up -d`; browse port 8001 on the host. The in-container smoke test still uses port 8000.

```powershell
docker compose restart prompt-engineering
docker compose ps
docker compose down
```

Check your existing session after restart to verify persistence. `down` removes the container/network but leaves the named data/cache volumes. Do not use `down -v` unless you intend to erase them. Back up private data before changing versions.

### Without Docker (optional)

In the project directory with a compatible Python installed:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.setup_keys
$env:FYP_MODE = "mock"
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

Python 3.13.5 was used for the verified suite. Windows 3.14 package installation has not been tested here; use a compatible Python 3.13 installation if dependencies fail. Docker uses its own Python 3.13 environment and does not require host Python. Local and Docker keys/databases are separate.

## 3. Run real Qwen at university later

Get permission to use the machine and Docker. Check the installed hardware, free memory/disk and driver compatibility. Copy this ZIP plus your trusted trained V4 adapter; **weights are not included**. Extract adapter files directly into `models/v4_adapter/`: `adapter_config.json`, `adapter_model.safetensors`, and tokenizer/chat-template files if supplied. No additional model or retraining. The first real run may download the corresponding base weights into the model-cache volume. Pin the exact training-compatible base revision by setting `FYP_MODEL_REVISION` (a full commit hash) if known; do not guess it.

### NVIDIA GPU (preferred if supported)

Check `nvidia-smi` on the host first. Windows Docker GPU access requires NVIDIA GPU, suitable drivers, and WSL 2; on Linux use configured NVIDIA Container Toolkit. See [official Windows GPU support](https://docs.docker.com/desktop/features/gpu/) and [Compose GPU support](https://docs.docker.com/compose/how-tos/gpu-support/). The existing Docker CUDA target uses PyTorch 2.11.0 CUDA 13 wheels; verify driver and GPU architecture support. FP32 needs considerable VRAM: the previous estimate was about 6 GiB just for model weights, not a total memory guarantee. Allow headroom for activations, cache, batching and framework overhead. Do not assume every university GPU is compatible.

```powershell
docker compose down
docker compose -f compose.yaml -f compose.cuda.yaml config
docker compose -f compose.yaml -f compose.cuda.yaml build
docker compose -f compose.yaml -f compose.cuda.yaml run --rm --no-deps prompt-engineering python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA')"
```

Continue only if CUDA is available and the device is suitable.

```powershell
docker compose -f compose.yaml -f compose.cuda.yaml run --rm --no-deps prompt-engineering python -m scripts.setup_keys
docker compose -f compose.yaml -f compose.cuda.yaml up -d
docker compose -f compose.yaml -f compose.cuda.yaml logs -f prompt-engineering
```

Use Ctrl+C to leave the log viewer (the detached service continues). When `/health` reports `mode: cuda`, run from another terminal:

```powershell
docker compose -f compose.yaml -f compose.cuda.yaml exec prompt-engineering python -m scripts.test_local_api --require-real-model
```

Stop with `docker compose -f compose.yaml -f compose.cuda.yaml down`. Use the same Compose files for all operations. A new computer generally has new Docker volumes and keys. Do not run two modes at once.

### CPU alternative (if no supported NVIDIA GPU, enough RAM)

```powershell
docker compose down
docker compose -f compose.yaml -f compose.cpu.yaml config
docker compose -f compose.yaml -f compose.cpu.yaml build
docker compose -f compose.yaml -f compose.cpu.yaml run --rm --no-deps prompt-engineering python -m scripts.setup_keys
docker compose -f compose.yaml -f compose.cpu.yaml up -d
docker compose -f compose.yaml -f compose.cpu.yaml logs -f prompt-engineering
```

Expect `mode: cpu`; run `docker compose -f compose.yaml -f compose.cpu.yaml exec prompt-engineering python -m scripts.test_local_api --require-real-model`. Stop with the matching `down` command. CPU may be slow and the FP32 model may exceed available RAM; Docker does not supply extra compute. Neither real image has been built/tested in the audit environment.

## 4. Benchmark real intelligence (after real mode starts)

Use a host Python client with lightweight requirements, not another model. The script writes a CSV to the current folder; in a read-only container use a writable mounted path if needed. On the host:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_user_prompts --limit 5 --output smoke_evaluation.csv
.\.venv\Scripts\python.exe -m scripts.evaluate_user_prompts --output prompt_evaluation.csv
```

Review the semantic columns manually. Record optimization quality, missing constraints, fallback rate, inference calls, tokens and latency. For raw historical system-prompt comparison see [ablation guide](docs/SYSTEM_PROMPT_ABLATION.md). Stop the real service before running that offline comparison so it does not load a second model instance. See [verification history](docs/VERIFICATION.md). Mock mode cannot prove AI accuracy.

## 5. Integration and operational safeguards

API contract v1.0 remains unchanged. Call `/sessions`, `/optimize`, `/clarify` when required, and `/messages` with the real downstream answer. Only `action: continue` plans should go to token compression; original requirements remain authoritative. The upstream service supplies detected output types and extracted sources. Communicate through HTTP/JSON, not direct cross-service imports or a shared SQLite file. Run one Uvicorn worker; scheduler, locks and rate limits are process-local. Loopback-only published port is intended for development, not public exposure. Future internal Compose networking can use `prompt-engineering:8000` after agreeing the contract. See API_CONTRACT.md for exact payloads.

Per-user request limits, session/exchange quotas, body limits, replay protection, non-root container, read-only filesystem, bounded scheduler and database backup are retained. Exact numerical and schema checks are deterministic; linguistic diagnostics are heuristic. No extra AI reviews or memory-ranking calls. Model semantics and downstream integration remain unverified. Full security scanning, model/dependency lock verification, real hardware tests, backups and network TLS/authentication design are still needed before production exposure.

Local backup example: `python -m scripts.backup_database backups/before_upgrade.sqlite`. Inside Docker, the database is at `/app/data/prompt_engineering.db`; use an authorized private writable destination, for example `/app/data/backups/before_upgrade.sqlite` then export privately if needed. A backup in the same volume does not protect against volume deletion.
