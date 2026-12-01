"""Test API waiting without loading a large model."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from app import create_app
from prompt_service.api.security import digest
from prompt_service.config import Settings
from prompt_service.infrastructure.model_backend import MockModelBackend as Backend

A = {'X-API-Key': 'alice-test-only'}
B = {'X-API-Key': 'bob-test-only'}


@pytest.fixture
def settings(tmp_path):
    s = replace(Settings(), db_path=tmp_path/'test.db',
                key_path=tmp_path/'keys.json')
    s.key_path.write_text(json.dumps({'alice': digest(A['X-API-Key']),
                                     'bob': digest(B['X-API-Key'])}))
    return s


def make_backend(release):
    class SlowMock(Backend):
        def run_batch(self, jobs):
            # Hold the model busy until the test lets it continue.
            if not release.wait(20):
                raise RuntimeError('Test gate timed out')
            return super().run_batch(jobs)
    return SlowMock


def session(client, headers=A):
    response = client.post('/sessions', headers=headers)
    assert response.status_code == 201
    return response.json()['session_id']


def optimize(client, sid, headers=A):
    return client.post('/optimize', headers=headers,
                       json={'session_id': sid, 'prompt': 'Explain queues.'})


def wait_for_counts(client, active, waiting):
    deadline = monotonic() + 8
    while monotonic() < deadline:
        stats = client.get('/health').json()['admission']
        if (stats['active'], stats['waiting']) == (active, waiting):
            return stats
        sleep(0.01)
    raise AssertionError(f'Expected active={active}, waiting={waiting}; got {stats}')


@pytest.mark.parametrize("total", [20, 64])
def test_requests_wait_and_finish(settings, total):
    release = Event()
    with TestClient(create_app(settings, make_backend(release))) as client:
        owners = [A if i % 2 == 0 else B for i in range(total)]
        ids = [session(client, headers) for headers in owners]
        with ThreadPoolExecutor(max_workers=total) as pool:
            futures = [pool.submit(optimize, client, sid, headers)
                       for sid, headers in zip(ids, owners)]
            try:
                wait_for_counts(client, 8, total - 8)
                # Non-inference endpoints remain usable during the burst.
                extra = session(client)
                assert client.get('/history/'+extra, headers=A).status_code == 200
            finally:
                release.set()
            results = [f.result(timeout=20) for f in futures]
        assert all(r.status_code == 200 for r in results)
        assert all(r.json()['action'] == 'continue' for r in results)
        assert all(r.json()['metrics']['api_queue_wait_ms'] >= 0 for r in results)
        wait_for_counts(client, 0, 0)


def test_queue_full_and_recovery(settings):
    release = Event()
    s = replace(settings, admission_cap=1, waiting_cap=1)
    with TestClient(create_app(s, make_backend(release))) as client:
        ids = [session(client) for _ in range(3)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(optimize, client, ids[0])
            try:
                wait_for_counts(client, 1, 0)
                second = pool.submit(optimize, client, ids[1])
                wait_for_counts(client, 1, 1)
                r = optimize(client, ids[2])
                assert r.status_code == 503 and r.headers['Retry-After'] == '5'
            finally:
                release.set()
            assert first.result(timeout=20).status_code == 200
            assert second.result(timeout=20).status_code == 200
        assert optimize(client, ids[2]).status_code == 200
        wait_for_counts(client, 0, 0)


def test_one_user_cannot_fill_all_slots(settings):
    release = Event()
    s = replace(settings, admission_cap=1, waiting_cap=3, user_cap=1)
    with TestClient(create_app(s, make_backend(release))) as client:
        alice, extra, bob = session(client), session(client), session(client, B)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(optimize, client, alice)
            try:
                wait_for_counts(client, 1, 0)
                r = optimize(client, extra)
                assert r.status_code == 429 and r.headers['Retry-After'] == '5'
                second = pool.submit(optimize, client, bob, B)
                wait_for_counts(client, 1, 1)
            finally:
                release.set()
            assert first.result(timeout=20).status_code == 200
            assert second.result(timeout=20).status_code == 200
        assert optimize(client, extra).status_code == 200
        wait_for_counts(client, 0, 0)


def test_wait_timeout_releases_capacity(settings):
    release = Event()
    s = replace(settings, admission_cap=1, waiting_cap=2, queue_wait_seconds=1)
    with TestClient(create_app(s, make_backend(release))) as client:
        ids = [session(client) for _ in range(2)]
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(optimize, client, ids[0])
            try:
                wait_for_counts(client, 1, 0)
                r = optimize(client, ids[1])
                assert r.status_code == 503
                assert 'Waiting time exceeded' in r.json()['detail']
                wait_for_counts(client, 1, 0)
                # Timed-out request has not started an exchange.
                assert client.get('/history/'+ids[1], headers=A).json()['exchanges'] == []
            finally:
                release.set()
            assert first.result(timeout=20).status_code == 200
        assert optimize(client, ids[1]).status_code == 200
        wait_for_counts(client, 0, 0)


def test_session_guard_and_unauthorized_requests_do_not_take_slots(settings):
    release = Event()
    s = replace(settings, admission_cap=1, waiting_cap=1)
    with TestClient(create_app(s, make_backend(release))) as client:
        alice, bob = session(client), session(client, B)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(optimize, client, alice)
            try:
                wait_for_counts(client, 1, 0)
                # A second prompt for the same chat must not consume a queue slot.
                assert optimize(client, alice).status_code == 409
                assert optimize(client, alice, B).status_code == 404
                assert client.post('/sessions/'+alice+'/cancel', headers=A).status_code == 409
                assert client.delete('/sessions/'+alice, headers=A).status_code == 409
                wait_for_counts(client, 1, 0)
                second = pool.submit(optimize, client, bob, B)
                wait_for_counts(client, 1, 1)
                assert optimize(client, alice, B).status_code == 404
            finally:
                release.set()
            assert first.result(timeout=20).status_code == 200
            assert second.result(timeout=20).status_code == 200
        wait_for_counts(client, 0, 0)
        assert client.post('/sessions/'+alice+'/cancel', headers=A).status_code == 200
        assert optimize(client, alice).status_code == 200
