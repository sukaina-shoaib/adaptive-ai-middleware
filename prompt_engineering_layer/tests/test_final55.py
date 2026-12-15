from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from model_infrastructure.inference import generation_schema
from tests.test_final53 import Backend


def run(groups, types, action='ready', question=''):
    backend = Backend(dict(action=action, question=question, techniques=['context enrichment'], constraints=['No external libraries'], groups=groups))
    config = ReleaseConfig(single_pass=True, task_first=True, unified_first=True, group_first=True, atomic_handoff=True, bounded_repair=True)
    response = PromptEngineeringEngine(backend, config).engineer(EngineerRequest(prompt='Explain binary search and implement it. No external libraries.', selected_output_types=types, styles=['beginner']))
    assert len(backend.calls) == 1
    assert 'groups' in generation_schema(config)['properties']
    return response


def test_related_outputs_one_exact_prompt():
    prompt = 'Explain binary search on a sorted array, then implement the same algorithm in Python without external libraries.'
    result = run([dict(prompt=prompt, output_types=['text','code'], refs=[])], ['text','code'])
    assert result.action == 'ready'
    assert len(result.routing_groups) == 1
    assert result.routing_groups[0]['prompt'] == prompt
    assert result.compression_input['compression_units'][0]['prompt'] == prompt
    assert result.routing_groups[0]['output_types'] == ['text','code']
    assert all(not j.depends_on for j in result.engineered_prompts)
    assert result.compression_input['protected_metadata']['constraints'] == ['No external libraries']


def test_independent_groups():
    result = run([dict(prompt='Explain DNS caching.', output_types=['text'], refs=[]), dict(prompt='Draw a butterfly.', output_types=['diagram'], refs=[])], ['text','diagram'])
    assert [g['prompt'] for g in result.routing_groups] == ['Explain DNS caching.', 'Draw a butterfly.']


def test_clarification_no_handoff():
    result = run([], ['chart'], 'clarify', 'What values should the chart show?')
    assert result.action == 'clarify'
    assert not result.routing_groups and not result.compression_input
