import json
import hashlib
from pathlib import Path
from dataclasses import dataclass


@dataclass
class ReleaseConfig:
    version: str = 'release-2.0'
    model_name: str = 'Qwen/Qwen3-4B'
    adapter: str = 'models/baseline'
    max_tokens: int = 768
    backend: str = 'fp16'
    db_path: str = 'askly.sqlite'
    repair: bool = True
    structured: bool = False
    adaptive: bool = False
    selective: bool = False
    single_pass: bool = False
    semantic_audit: bool = False
    max_input_tokens: int = 4096
    exact_cache: bool = False
    bounded_repair: bool = False
    acceptance_gate: bool = False
    canonical_metadata: bool = False
    atomic_handoff: bool = False
    final_review: bool = False
    compact_plan: bool = False
    group_first: bool = False
    task_first: bool = False
    unified_first: bool = False


class CheckpointVerifier:
    def verify(self, config):
        folder = Path(config.adapter)
        metadata = json.loads((folder/'adapter_config.json').read_text())
        if metadata['base_model_name_or_path'] != config.model_name:
            raise ValueError('Adapter and base model mismatch')
        weights = folder/'adapter_model.safetensors'
        expected = (folder/'sha256.txt').read_text().strip()
        with weights.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError('Adapter checksum mismatch')


