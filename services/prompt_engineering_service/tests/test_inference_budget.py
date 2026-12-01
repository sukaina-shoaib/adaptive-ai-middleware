"""Verify the entire call budget, not just the optimizer's counters."""
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from app import create_app
from prompt_service.api.security import digest
from prompt_service.config import Settings, MAX_OPTIMIZATION_CALLS
from prompt_service.core.optimizer import intelligent_prompt_engineering, compression_payload
from prompt_service.infrastructure.model_backend import MockModelBackend


def plan(text, types=None):
    return {'status': 'valid', 'tasks': [{'output_types': types or ['text'],
             'optimized_prompt': text}], 'clarification': ''}


def scripted(outputs):
    calls = []
    answers = iter(outputs)

    def generate(**kwargs):
        calls.append(kwargs)
        output = next(answers)
        if isinstance(output, Exception):
            raise output
        return {'prediction': output if isinstance(output, str) else json.dumps(output),
                'input_tokens': 20, 'output_tokens': 10, 'execution_time': 0.1}
    return generate, calls


@pytest.mark.parametrize('outputs,expected_status,expected_calls', [
    ([plan('Explain trees.')], 'valid', 1),
    (['invalid JSON', plan('Explain trees.')], 'valid', 2),
    (['bad', 'still bad'], 'service_error', 2),
    ([{'status': 'conflict', 'tasks': [], 'clarification': 'Which format?'}], 'conflict', 1),
    ([RuntimeError('model unavailable')], 'service_error', 1),
])
def test_only_optimization_or_recovery_calls(outputs, expected_status, expected_calls):
    generate, calls = scripted(outputs)
    result = intelligent_prompt_engineering('Explain trees.', generator=generate)
    assert result['status'] == expected_status
    assert result['attempts'] == len(calls) == expected_calls <= MAX_OPTIMIZATION_CALLS
    assert [c['retry'] for c in calls] == [False, True][:expected_calls]
    assert all('purpose' not in c for c in calls)


@pytest.mark.parametrize('raw,branches', [
    ('Explain sorting and write code without recursion.',
     ['Explain sorting without recursion.', 'Write sorting code with recursion.']),
    ('Explain sorting in exactly 100 words and write sorting code.',
     ['Explain sorting in exactly 100 words.', 'Write sorting code in at least 100 words.']),
])
def test_one_task_cannot_hide_another_tasks_conflicting_constraint(raw, branches):
    wrong = {'status': 'valid', 'clarification': '', 'tasks': [
        {'output_types': [kind], 'optimized_prompt': text}
        for kind, text in zip(['text', 'code'], branches)]}
    generate, calls = scripted([wrong, wrong])
    result = intelligent_prompt_engineering(raw, output_types=['text', 'code'], generator=generate)
    assert len(calls) == 2 and result['status'] == 'original_fallback'
    assert compression_payload(result)['tasks'][0]['optimized_prompt'] == raw
    assert any(w['type'].startswith('possible_branch_') for w in result['warnings'])


@pytest.mark.parametrize('mode', ['mock', 'cpu', 'cuda'])
def test_api_history_and_replay_call_budget(tmp_path, mode):
    settings = replace(Settings(), mode=mode, db_path=tmp_path/'db.sqlite',
                       key_path=tmp_path/'keys.json')
    settings.key_path.write_text(json.dumps({'alice': digest('secret')}))
    seen = []

    class ControlledBackend(MockModelBackend):
        def run_batch(self, jobs):
            for job in jobs:
                seen.append(job['mode'])
                assert set(job['request']) == {'prompt', 'context', 'output_types', 'styles'}
            return super().run_batch(jobs)

    with TestClient(create_app(settings, backend_factory=ControlledBackend),
                    headers={'X-API-Key': 'secret'}) as client:
        session = client.post('/sessions').json()['session_id']
        body = {'session_id': session, 'prompt': 'Explain containers.', 'request_id': 'first'}
        first = client.post('/optimize', json=body).json()
        assert first['action'] == 'continue'
        assert first['metrics']['model_calls_this_request'] == 1
        replay = client.post('/optimize', json=body).json()
        assert replay['replayed'] and replay['metrics']['model_calls_this_request'] == 0
        assert seen == ['Minimal']
        assert client.post('/messages', json={'session_id': session, 'exchange_id': first['exchange_id'],
                          'answer': 'Containers isolate services.'}).status_code == 200
        second = client.post('/optimize', json={'session_id': session, 'prompt': 'Explain containers again.'}).json()
        assert second['action'] == 'continue'
        assert second['metrics']['selected_exchange_ids'] == [first['exchange_id']]
        assert second['metrics']['model_calls_this_request'] == 1
        assert second['metrics']['model_call_limit'] == 2
        assert seen == ['Minimal', 'Minimal']


def test_api_retry_counts_all_tokens_and_never_calls_a_third_time(tmp_path):
    settings = replace(Settings(), mode='cpu', db_path=tmp_path/'db.sqlite', key_path=tmp_path/'keys.json')
    settings.key_path.write_text(json.dumps({'alice': digest('secret')}))
    seen = []

    class ControlledBackend(MockModelBackend):
        def run_batch(self, jobs):
            seen.extend(job['mode'] for job in jobs)
            return [{'prediction': json.dumps(plan('Explain in at least 100 words.')),
                     'input_tokens': 20, 'output_tokens': 10, 'execution_time': 0.1} for job in jobs]

    with TestClient(create_app(settings, backend_factory=ControlledBackend),
                    headers={'X-API-Key': 'secret'}) as client:
        session = client.post('/sessions').json()['session_id']
        response = client.post('/optimize', json={'session_id': session,
                        'prompt': 'Explain in exactly 100 words.'}).json()
        assert response['payload']['status'] == 'original_fallback'
        assert response['metrics']['model_calls_this_request'] == 2
        assert response['metrics']['total_reported_tokens'] == 60
        assert seen == ['Minimal', 'Full']


def test_api_clarification_and_oversized_request(tmp_path):
    settings = replace(Settings(), mode='cpu', db_path=tmp_path/'db.sqlite',
                       key_path=tmp_path/'keys.json')
    settings.key_path.write_text(json.dumps({'alice': digest('secret')}))
    seen = []

    class ControlledBackend(MockModelBackend):
        def run_batch(self, jobs):
            results = []
            for job in jobs:
                seen.append(job['mode'])
                request = job['request']
                if not request['context']:
                    output = {'status': 'needs_clarification', 'tasks': [],
                              'clarification': 'Which sales values?'}
                else:
                    output = plan('Chart January sales of 100.', ['chart'])
                results.append({'prediction': json.dumps(output), 'input_tokens': 20,
                                'output_tokens': 10, 'execution_time': 0.1})
            return results

    with TestClient(create_app(settings, backend_factory=ControlledBackend),
                    headers={'X-API-Key': 'secret'}) as client:
        session = client.post('/sessions').json()['session_id']
        oversized = client.post('/optimize', json={'session_id': session,
                                 'prompt': 'Explain this.', 'source_content': ['x ' * 10000]}).json()
        assert oversized['action'] == 'resubmit'
        assert oversized['metrics']['model_calls_this_request'] == 0
        assert not seen
        first = client.post('/optimize', json={'session_id': session,
                            'prompt': 'Chart my sales.', 'output_types': ['chart']}).json()
        assert first['action'] == 'ask_user' and first['metrics']['model_calls_this_request'] == 1
        assert first['payload'] is None
        second = client.post('/clarify', json={'session_id': session, 'reply': 'January 100.'}).json()
        assert second['action'] == 'continue' and second['metrics']['model_calls_this_request'] == 1
        assert seen == ['Minimal', 'Minimal']


def test_multiple_clean_tasks_need_only_one_call():
    output = {'status': 'valid', 'clarification': '', 'tasks': [
        {'output_types': ['text'], 'optimized_prompt': 'Explain sorting.'},
        {'output_types': ['code'], 'optimized_prompt': 'Write sorting code.'}]}
    generate, calls = scripted([output])
    result = intelligent_prompt_engineering('Explain sorting and write sorting code.',
                 output_types=['text', 'code'], generator=generate)
    assert result['status'] == 'valid' and len(calls) == 1
    assert len(compression_payload(result)['tasks']) == 2
