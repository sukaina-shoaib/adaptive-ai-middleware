from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final51 import candidate, task
import json

class Backend:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []
    def generate(self, messages):
        self.calls.append(messages)
        return self.raw

def test_no_style_templates_and_technique_filter():
    raw = candidate([task('T1', 'text')])
    raw['techniques'] = ['refine', 'beginner', 'chart', 'refine']
    backend = Backend(raw)
    config = ReleaseConfig(single_pass=True, task_first=True, group_first=True, atomic_handoff=True)
    result = PromptEngineeringEngine(backend, config).engineer(EngineerRequest(prompt='Explain DNS.', styles=['beginner', 'detailed'], selected_output_types=['text']))
    assert result.action == 'ready'
    assert len(backend.calls) == 1
    payload = json.loads(backend.calls[0][1]['content'])
    assert 'style_requirements' not in payload
    assert payload['styles'] == ['beginner', 'detailed']
    assert result.techniques == ['refine']
    assert result.compression_input['protected_metadata']['style_requirements'] == ['beginner', 'detailed']
    assert result.routing_groups[0]['style_requirements'] == ['beginner', 'detailed']
