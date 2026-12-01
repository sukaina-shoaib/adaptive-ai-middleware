"""Small focused tests for the refactor, schema and HTTP boundary."""
import asyncio
import json
from dataclasses import replace
from fastapi.testclient import TestClient
from prompt_service.config import Settings
from prompt_service.api.security import digest, identify
from prompt_service.api.security import RequestGuard
from prompt_service.infrastructure.model_backend import create_model_backend, MockModelBackend
from app import create_app


def make_settings(tmp_path):
    settings = replace(Settings(), db_path=tmp_path/'test.db', key_path=tmp_path/'keys.json')
    settings.key_path.write_text(json.dumps({'alice': digest('private-test-key')}))
    return settings


def test_mock_factory_does_not_require_model_files(tmp_path):
    settings = replace(Settings(), adapter_path=tmp_path/'missing')
    backend = create_model_backend(settings)
    assert isinstance(backend, MockModelBackend)
    job = backend.prepare('Explain queues.')
    result = backend.run_batch([job])[0]
    assert result['output_tokens'] == 0
    assert json.loads(result['prediction'])['tasks'][0]['optimized_prompt'] == 'Explain queues.'


def test_request_and_response_schemas(tmp_path):
    headers = {'X-API-Key': 'private-test-key'}
    with TestClient(create_app(make_settings(tmp_path))) as client:
        session_id = client.post('/sessions', headers=headers).json()['session_id']
        for extra in ({'detected_output_types': ['code', 'code']}, {'new_topic': 'false'}, {'history_ids': [1, 1]}):
            response = client.post('/optimize', headers=headers, json={'session_id': session_id, 'prompt': 'Explain queues.', **extra})
            assert response.status_code == 422
        result = client.post('/optimize', headers=headers, json={'session_id': session_id, 'prompt': 'Explain queues.'})
        assert result.status_code == 200
        assert result.json()['payload']['authority'] == 'original'
        assert result.headers['X-Content-Type-Options'] == 'nosniff'
        schema = client.get('/openapi.json').json()
        assert 'OptimizationResponse' in schema['components']['schemas']
        assert 'OptimizationPayload' in schema['components']['schemas']


def test_authentication_rejects_oversized_and_nonascii_keys():
    keys = {'alice': digest('good')}
    assert identify(keys, 'good') == 'alice'
    assert identify(keys, 'a' * 1000) is None
    assert identify(keys, 'é') is None


def test_slow_request_body_has_deadline():
    async def exercise():
        sent = []
        async def inner(scope, receive, send):
            raise AssertionError('Slow body must not reach handler')
        async def receive():
            await asyncio.sleep(1)
            return {'type': 'http.request', 'body': b'{}'}
        async def send(message):
            sent.append(message)
        scope = {'type':'http', 'method':'POST', 'headers':[], 'state':{}}
        await RequestGuard(inner, 1024, body_read_seconds=0.01)(scope, receive, send)
        assert sent[0]['status'] == 408
        assert (b'cache-control', b'no-store') in sent[0]['headers']
    asyncio.run(exercise())


def test_scheduler_readiness_reports_dead_worker(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as client:
        client.app.state.scheduler.close()
        assert client.get('/health').status_code == 503
