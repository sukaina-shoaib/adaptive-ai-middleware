import os
from pathlib import Path
from model_infrastructure.configuration import ReleaseConfig
from model_infrastructure.inference import InferenceBackend
from data.sqlite_storage import SQLiteStorage
from persistence.repositories import SessionRepository, ExactResultRepository
from business.engine import PromptEngineeringEngine
from presentation.api import create_app

def build_engine():
    config = ReleaseConfig(
        adapter=os.getenv('PE_ADAPTER','models/final43_candidate'),
        backend=os.getenv('PE_BACKEND','fp16'),
        structured=os.getenv('PE_STRUCTURED','1')=='1',
        repair=False,
        adaptive=False,
        selective=False,
        semantic_audit=False,
        single_pass=True,
        max_input_tokens=int(os.getenv('PE_MAX_INPUT_TOKENS','8192')),
        max_tokens=int(os.getenv('PE_MAX_OUTPUT_TOKENS','1536')),
        version='final-4.7',
        exact_cache=os.getenv("PE_BENCHMARK","1")!="1",
        bounded_repair=True,
        acceptance_gate=False,
        canonical_metadata=False,
        atomic_handoff=True,
        group_first=True,
        compact_plan=True,
        final_review=os.getenv("PE_FINAL_REVIEW","0")=="1",
    )
    config.adapter = str((Path(__file__).resolve().parent / config.adapter).resolve())
    config.db_path = str(Path(__file__).resolve().parent / config.db_path)
    storage = SQLiteStorage(config.db_path)
    return PromptEngineeringEngine(InferenceBackend(config),config,SessionRepository(storage),ExactResultRepository(storage))

if __name__ == '__main__':
    import uvicorn
    key = os.environ['PE_SERVICE_KEY']
    uvicorn.run(create_app(build_engine(),key),host='127.0.0.1',port=8080)
