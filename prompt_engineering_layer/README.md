# Askly Prompt Engineering Layer — Final 4.7 Clean

Independent FastAPI microservice. Same Final 4.7 runtime logic and trained adapter. No retraining required.

## Read the code in this order
1. `main.py` — configure and assemble the service.
2. `presentation/api.py` — HTTP endpoints and PEClient.
3. `business/domain.py` — request, response, validation and plan classes.
4. `business/engine.py` — orchestrates context, inference, planning and compression handoff.
5. `model_infrastructure/inference.py` — Qwen inference.
6. `business/structured_plan.py`, `group_planning.py`, `grouping.py`, `graph_repair.py` — task dependencies and repair.
7. `business/handoff.py` — packet for SDTC.
8. `persistence/repositories.py`, `data/sqlite_storage.py` — session and cache storage.
Other business modules support optional validation and earlier execution modes retained for compatibility.

## Run
From this directory, install `python -m pip install -r requirements.txt` in a suitable Python environment with CUDA PyTorch installed for GPU inference. Run `python -m unittest discover -v` for CPU regression tests. For GPU execution use the accompanying Kaggle notebook. For local API set `PE_SERVICE_KEY` in your environment and run `python main.py`. Default API is http://127.0.0.1:8080/docs. POST /v1/engineer uses X-API-Key. Do not commit credentials or session databases.

## Training and evaluation
Only the active adapter is shipped. The final training dataset and separate validation dataset are preserved. `training/train.py` is optional historical training code: to reproduce the original fine-tuning, set PE_TRAINING_PARENT_ADAPTER to the original final35_candidate adapter from your backup; training writes the active adapter, so back it up first. `tests/legacy_examples.jsonl` is a regression fixture, not a second training dataset. `evaluation/regression_cases.json` is the 40-case evaluation input.

## Changes
Old adapters, obsolete experiments, duplicate root import shims and old documentation removed. Tests moved into tests/ and imports updated. The historical baseline and corrective adapter checksum tests now verify the shipped active adapter. External HTTP and compression packet contracts unchanged. Python callers should import from the actual layer modules rather than removed root shims. The original ZIP remains the archive. GPU inference and live integration must be verified separately.
