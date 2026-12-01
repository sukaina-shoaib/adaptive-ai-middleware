"""Verify durable prompt history, including upgrades of existing SQLite files."""
import json
import sqlite3
from fastapi.testclient import TestClient
from app import create_app
from prompt_service.infrastructure.database import ConversationStore
from test_api import settings, A, B, new_session, optimize, record, ClarifyingBackend, Backend


class RewritingBackend(Backend):
    """A distinct simulated rewrite so context tests can detect accidental reuse."""
    def run_batch(self, jobs):
        results = super().run_batch(jobs)
        for result in results:
            prediction = json.loads(result['prediction'])
            for task in prediction['tasks']:
                task['optimized_prompt'] += ' OPTIMIZED_ONLY_MARKER'
            result['prediction'] = json.dumps(prediction)
        return results


def test_store_both_prompts_without_receipt_and_reopen(settings):
    raw = '  Explain queues in easy words.  '
    with TestClient(create_app(settings, RewritingBackend)) as client:
        session = new_session(client)
        result = optimize(client, session, raw).json()
        assert result['action'] == 'continue'
        payload = result['payload']
        assert 'OPTIMIZED_ONLY_MARKER' in payload['tasks'][0]['optimized_prompt']
        row = client.get('/history/' + session, headers=A).json()['exchanges'][0]
        assert row['original']['raw'] == raw
        assert row['optimized_payload'] == payload
        assert row['state'] == 'awaiting_answer'
        assert client.get('/history/' + session, headers=B).status_code == 404
        assert record(client, session, result['exchange_id'], 'Actual FIFO answer').status_code == 200
    with TestClient(create_app(settings)) as client:
        row = client.get('/history/' + session, headers=A).json()['exchanges'][0]
        assert row['optimized_payload'] == payload
        assert row['original']['raw'] == raw
        assert row['transcript'][-1]['content'] == 'Actual FIFO answer'
        follow = optimize(client, session, 'Explain it.').json()
        context = ' '.join(follow['payload']['original']['context'])
        assert 'Actual FIFO answer' in context and 'Explain queues' in context
        assert 'OPTIMIZED_ONLY_MARKER' not in context
        assert client.post('/sessions/' + session + '/cancel', headers=A).status_code == 200
        row = client.get('/history/' + session, headers=A).json()['exchanges'][0]
        assert row['state'] == 'cancelled'
        assert row['optimized_payload'] == follow['payload']
        assert client.delete('/sessions/' + session + '/permanent', headers=A).status_code == 200
    with sqlite3.connect(settings.db_path) as db:
        assert db.execute('SELECT COUNT(*) FROM conversation_exchanges').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM request_replay_cache').fetchone()[0] == 0


def test_clarification_saves_plan_only_when_ready(settings):
    with TestClient(create_app(settings, ClarifyingBackend)) as client:
        session = new_session(client)
        result = optimize(client, session, 'Create my sales chart.', output_types=['chart']).json()
        row = client.get('/history/' + session, headers=A).json()['exchanges'][0]
        assert result['action'] == 'ask_user' and row['optimized_payload'] is None
        reply = client.post('/clarify', headers=A, json={'session_id': session, 'reply': 'January 100.', 'request_id': 'reply-1'}).json()
        assert reply['action'] == 'continue'
        assert reply['exchange_id'] == result['exchange_id']
        row = client.get('/history/' + session, headers=A).json()['exchanges'][0]
        assert row['original']['raw'] == 'Create my sales chart.'
        assert row['optimized_payload'] == reply['payload']
        assert row['transcript'][-1]['content'] == 'January 100.'
        # Receipt expiry/eviction must not remove the accepted plan.
        with sqlite3.connect(settings.db_path) as db:
            db.execute('DELETE FROM request_replay_cache')
        assert client.get('/history/' + session, headers=A).json()['exchanges'][0]['optimized_payload'] == reply['payload']


def test_legacy_database_upgrade_keeps_old_history(settings):
    # Create a database with the previous schema, then simulate startup of the new release.
    with TestClient(create_app(settings)) as client:
        session = new_session(client)
        result = optimize(client, session, 'Old prompt.').json()
        assert record(client, session, result['exchange_id'], 'Old answer.').status_code == 200
    with sqlite3.connect(settings.db_path) as db:
        db.execute('ALTER TABLE conversation_exchanges DROP COLUMN optimized_prompt_data')
    store = ConversationStore(settings.db_path)
    row = store.history('alice', session)[0]
    assert row['original']['raw'] == 'Old prompt.'
    assert row['optimized_payload'] is None
    assert row['transcript'][-1]['content'] == 'Old answer.'
    with TestClient(create_app(settings)) as client:
        assert client.get('/history/' + session, headers=A).json()['exchanges'][0]['optimized_payload'] is None
        result = optimize(client, session, 'New prompt.').json()
        assert result['action'] == 'continue'
        assert client.get('/history/' + session, headers=A).json()['exchanges'][0]['optimized_payload'] == result['payload']
