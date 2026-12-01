"""Regression tests: controlled model outputs, no AI accuracy claims."""
import json
from dataclasses import replace
from threading import Event, Thread
from time import monotonic, sleep

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app import create_app
from scripts.backup_database import backup_database
from prompt_service.api.security import digest
from prompt_service.api.security import RateLimiter
from prompt_service.config import Settings
from prompt_service.core.optimizer import intelligent_prompt_engineering, compression_payload
from prompt_service.core.validation import prepare_original
from prompt_service.infrastructure.database import ConversationStore, StorageQuotaError
from prompt_service.infrastructure.scheduler import BatchScheduler


def fake_generator(*texts):
    responses = iter(texts)
    def generate(**kwargs):
        text = next(responses)
        data = {'status': 'valid', 'clarification': '', 'tasks': [
            {'output_types': kwargs['output_types'], 'optimized_prompt': text}]}
        return {'prediction': json.dumps(data), 'input_tokens': 20,
                'output_tokens': 10, 'execution_time': 0.1}
    return generate


@pytest.mark.parametrize('original,wrong', [
    ('Explain Python sorting without recursion.', 'Explain Python sorting.'),
    ('Explain in exactly 100 words.', 'Explain in at least 100 words.'),
    ('Write a Python script for addition.', 'Write a Python script for subtraction.'),
    ('Use at most 15 words.', 'Use at least 15 words.'),
    ('Use 5 kg of flour.', 'Use 5 g of flour.'),
    ('Explain only Python.', 'Explain Python.'),
    ('Write Python code without recursion.', 'Write Python code with recursion.'),
])
def test_bad_rewrite_retries_and_falls_back(original, wrong):
    result = intelligent_prompt_engineering(original, generator=fake_generator(wrong, wrong))
    assert result['attempts'] == 2
    assert result['status'] == 'original_fallback'
    payload = compression_payload(result)
    assert payload['tasks'][0]['optimized_prompt'] == original
    assert payload['routing_mode'] == 'unsplit'
    assert payload['authority'] == 'original'


def test_retry_can_recover():
    original = 'Explain in exactly 100 words.'
    result = intelligent_prompt_engineering(original, generator=fake_generator(
        'Explain in at least 100 words.', original))
    assert result['attempts'] == 2 and result['status'] == 'valid'
    assert result['selected_candidate'] == 'Full'


@pytest.mark.parametrize('original,correct', [
    ('Explain in at most 50 words.', 'Explain in no more than 50 words.'),
    ('Write code without recursion.', 'Write iterative code.'),
    ('Use a minimum of 5 examples.', 'Use at least 5 examples.'),
    ('I dont get fractions help', 'Explain fractions in simple language.'),
    ('Write a Python script for addition.', 'Write Python code for addition.'),
])
def test_supported_paraphrases_keep_first_pass(original, correct):
    result = intelligent_prompt_engineering(original, generator=fake_generator(correct))
    assert result['attempts'] == 1 and result['status'] == 'valid'


def test_rate_limit_resets_and_isolates_users():
    clock = [0]
    limiter = RateLimiter(limit=2, window=60, clock=lambda: clock[0])
    limiter.check('alice')
    limiter.check('alice')
    with pytest.raises(HTTPException) as error:
        limiter.check('alice')
    assert error.value.status_code == 429
    assert error.value.headers['Retry-After'] == '60'
    limiter.check('bob')
    clock[0] = 60
    limiter.check('alice')


def settings_for(tmp_path, **kwargs):
    settings = replace(Settings(), db_path=tmp_path/'test.db', key_path=tmp_path/'keys.json', **kwargs)
    settings.key_path.write_text(json.dumps({'alice': digest('test-key'), 'bob': digest('other-key')}))
    return settings


def test_api_rate_limit(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, requests_per_minute=2))) as client:
        headers = {'X-API-Key': 'test-key'}
        assert client.post('/sessions', headers=headers).status_code == 201
        assert client.post('/sessions', headers=headers).status_code == 201
        rejected = client.post('/sessions', headers=headers)
        assert rejected.status_code == 429 and 'Retry-After' in rejected.headers
        assert client.post('/sessions', headers={'X-API-Key': 'other-key'}).status_code == 201


def test_session_quota_counts_recycle_bin(tmp_path):
    store = ConversationStore(tmp_path/'db.sqlite', sessions_per_user=1)
    session = store.create_session('alice')
    store.delete_session('alice', session)
    with pytest.raises(StorageQuotaError):
        store.create_session('alice')
    store.create_session('bob')
    store.permanently_delete_session('alice', session)
    assert store.create_session('alice') != session


def test_api_exchange_limit_allows_completion(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, exchanges_per_session=1)),
                    headers={'X-API-Key': 'test-key'}) as client:
        session = client.post('/sessions').json()['session_id']
        data = {'session_id': session, 'prompt': 'Explain trees.'}
        first = client.post('/optimize', json=data)
        assert first.status_code == 200
        exchange = first.json()['exchange_id']
        assert client.post('/messages', json={'session_id': session, 'exchange_id': exchange,
                                                'answer': 'Trees are plants.'}).status_code == 200
        before = client.app.state.scheduler.metrics()['inference_attempts_finished']
        assert client.post('/optimize', json=data).status_code == 409
        assert client.app.state.scheduler.metrics()['inference_attempts_finished'] == before


def test_backup_restores_data_without_overwriting(tmp_path):
    store = ConversationStore(tmp_path/'db.sqlite')
    session = store.create_session('alice')
    original = prepare_original('Explain trees.')
    exchange = store.save('alice', session, [{'role': 'user', 'content': 'Explain trees.'}], original, 'complete')
    target = backup_database(tmp_path/'db.sqlite', tmp_path/'backup.sqlite')
    reopened = ConversationStore(target)
    assert reopened.get('alice', session, exchange)['original'] == original
    with pytest.raises(FileExistsError):
        backup_database(tmp_path/'db.sqlite', target)


def test_stalled_worker_shutdown_is_bounded():
    running = Event()
    release = Event()
    def runner(jobs):
        running.set()
        release.wait(3)
        return ['done'] * len(jobs)
    scheduler = BatchScheduler(max_batch=1, max_queue=1, runner=runner, timeout=0.03)
    def submit():
        try:
            scheduler.submit({'ids': [1]}, timeout=1)
        except Exception:
            pass
    first = Thread(target=submit)
    queued = Thread(target=submit)
    try:
        first.start()
        assert running.wait(1)
        queued.start()
        deadline = monotonic() + 1
        while scheduler.queue.empty() and monotonic() < deadline:
            sleep(0.005)
        assert not scheduler.queue.empty()
        sleep(0.04)
        assert not scheduler.is_healthy()
        start = monotonic()
        assert scheduler.close(wait_seconds=0.03) is False
        assert monotonic() - start < 0.5
        queued.join(0.5)
        assert not queued.is_alive()
    finally:
        release.set()
        first.join(1)
        queued.join(1)
        assert scheduler.close(1)


def test_model_revision_must_be_full_commit():
    with pytest.raises(ValueError):
        Settings(model_revision='main')
    assert Settings(model_revision='a'*40).model_revision == 'a'*40
