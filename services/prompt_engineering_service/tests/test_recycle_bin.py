"""Recycle bin, owner isolation, retention, and legacy schema migration."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
from app import create_app
from prompt_service.infrastructure.database import ConversationStore
from test_api import settings, A, B, new_session, optimize, record


def test_delete_restore_preserves_original_optimized_and_answer(settings):
    with TestClient(create_app(settings)) as client:
        session_id = new_session(client)
        result = optimize(client, session_id, 'Explain FIFO queues.', request_id='turn-1').json()
        assert record(client, session_id, result['exchange_id'], 'Actual FIFO answer.').status_code == 200
        original_history = client.get('/history/' + session_id, headers=A).json()
        path = '/sessions/' + session_id
        deleted = client.delete(path, headers=A).json()
        assert deleted['status'] == 'deleted'
        assert (datetime.fromisoformat(deleted['purge_after']) - datetime.fromisoformat(deleted['deleted_at'])).days == 30
        assert client.delete(path, headers=A).json() == deleted
        assert client.get('/history/' + session_id, headers=A).status_code == 404
        assert optimize(client, session_id, request_id='turn-1').status_code == 404
        assert record(client, session_id, result['exchange_id'], 'Actual FIFO answer.').status_code == 404
        assert client.get('/sessions/deleted', headers=A).json()['conversations'][0]['session_id'] == session_id
        assert client.get('/sessions/deleted', headers=B).json()['conversations'] == []
        assert client.get('/sessions/deleted').status_code == 401
        assert client.post(path + '/restore', headers=B).status_code == 404
        assert client.delete(path + '/permanent', headers=B).status_code == 404
        store = client.app.state.engine.store
        with store.connect() as db:
            assert db.execute('SELECT COUNT(*) FROM conversation_exchanges').fetchone()[0] == 1
            if store.fts:
                assert db.execute('SELECT COUNT(*) FROM conversation_search').fetchone()[0] == 0
    # Soft deletion and data persist even across service restarts.
    with TestClient(create_app(settings)) as client:
        assert client.get('/history/' + session_id, headers=A).status_code == 404
        assert client.post(path + '/restore', headers=A).status_code == 200
        assert client.post(path + '/restore', headers=A).status_code == 200
        assert client.get('/sessions/deleted', headers=A).json()['conversations'] == []
        assert client.get('/history/' + session_id, headers=A).json() == original_history
        store = client.app.state.engine.store
        assert store.search('alice', session_id, ['FIFO'])[0]['id'] == result['exchange_id']
        follow = optimize(client, session_id, 'Explain it.').json()
        assert 'Actual FIFO answer.' in ' '.join(follow['payload']['original']['context'])
        assert client.delete(path, headers=A).status_code == 200
        assert client.post(path + '/restore', headers=A).status_code == 200
        # Pending downstream work is cancelled on deletion, not resurrected.
        assert client.get('/history/' + session_id, headers=A).json()['exchanges'][0]['state'] == 'cancelled'
        assert client.delete(path + '/permanent', headers=A).status_code == 200
        assert client.post(path + '/restore', headers=A).status_code == 404
        with store.connect() as db:
            for table in ['conversations', 'conversation_exchanges', 'request_replay_cache']:
                assert db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == 0
            if store.fts:
                assert db.execute('SELECT COUNT(*) FROM conversation_search').fetchone()[0] == 0


def test_expiry_cleanup_and_other_conversation_untouched(settings):
    with TestClient(create_app(settings)) as client:
        expired = new_session(client)
        active = new_session(client, B)
        for sid, owner in [(expired, A), (active, B)]:
            result = optimize(client, sid, headers=owner, request_id='same-id').json()
            assert record(client, sid, result['exchange_id'], 'Answer.', headers=owner).status_code == 200
        assert client.delete('/sessions/' + expired, headers=A).status_code == 200
        store = client.app.state.engine.store
        with store.connect() as db:
            db.execute('UPDATE conversations SET purge_after=? WHERE session_id=?',
                       ((datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat(), expired))
        assert client.post('/sessions/' + expired + '/restore', headers=A).status_code == 404
        assert client.get('/sessions/deleted', headers=A).json()['conversations'] == []
        assert store.purge_expired_conversations() == 1
        assert store.purge_expired_conversations() == 0
        assert client.get('/history/' + active, headers=B).status_code == 200
        with store.connect() as db:
            for table in ['conversations', 'conversation_exchanges', 'request_replay_cache']:
                assert db.execute(f'SELECT COUNT(*) FROM {table} WHERE session_id=?', (expired,)).fetchone()[0] == 0


def test_expired_conversations_removed_at_startup(settings):
    store = ConversationStore(settings.db_path, retention_days=1)
    session_id = store.create_session('alice')
    dates = store.delete_session('alice', session_id)
    assert (datetime.fromisoformat(dates['purge_after']) - datetime.fromisoformat(dates['deleted_at'])).days == 1
    with store.connect() as db:
        db.execute('UPDATE conversations SET purge_after=?', ('2000-01-01T00:00:00+00:00',))
    reopened = ConversationStore(settings.db_path)
    with reopened.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM conversations').fetchone()[0] == 0


def test_legacy_names_migrate_without_data_loss(settings):
    # Create a genuine old schema with original/optimized data, search and receipt.
    stamp = datetime.now(timezone.utc).isoformat()
    original = {'raw': 'Legacy prompt.', 'context': [], 'output_types': ['text'], 'styles': ['default'], 'source_content': []}
    payload = {'tasks': [{'optimized_prompt': 'Legacy optimized prompt.'}]}
    transcript = [{'role': 'user', 'content': 'Legacy prompt.'}, {'role': 'assistant', 'content': 'Legacy answer.'}]
    with sqlite3.connect(settings.db_path) as db:
        db.executescript('''
            CREATE TABLE sessions(session_id TEXT PRIMARY KEY,user_id TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
            CREATE TABLE exchanges(id INTEGER PRIMARY KEY AUTOINCREMENT,session_id TEXT NOT NULL REFERENCES sessions(session_id),transcript TEXT NOT NULL,original TEXT NOT NULL,optimized_payload TEXT,state TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
            CREATE TABLE request_receipts(session_id TEXT NOT NULL REFERENCES sessions(session_id),request_id TEXT NOT NULL,fingerprint TEXT NOT NULL,response TEXT NOT NULL,created_at REAL NOT NULL,PRIMARY KEY(session_id,request_id));
            CREATE INDEX session_history ON exchanges(session_id,state,id);
        ''')
        db.execute('INSERT INTO sessions VALUES (?,?,?,?)', ('old-session','alice',stamp,stamp))
        db.execute('INSERT INTO exchanges VALUES (?,?,?,?,?,?,?,?)', (17,'old-session',json.dumps(transcript),json.dumps(original),json.dumps(payload),'complete',stamp,stamp))
        db.execute('INSERT INTO request_receipts VALUES (?,?,?,?,?)', ('old-session','old-request','hash',json.dumps({'exchange_id':17}),datetime.now(timezone.utc).timestamp()))
        try:
            db.execute('CREATE VIRTUAL TABLE history_search USING fts5(body)')
            db.execute('INSERT INTO history_search(rowid,body) VALUES (?,?)', (17,json.dumps(transcript)))
        except sqlite3.OperationalError as exc:
            if 'no such module' not in str(exc).lower():
                raise
    for _ in range(2):
        store = ConversationStore(settings.db_path)
        row = store.history('alice','old-session')[0]
        assert row['id'] == 17 and row['original'] == original and row['optimized_payload'] == payload
        assert row['transcript'] == transcript
        assert store.receipt('alice','old-session','old-request')['response']['exchange_id'] == 17
        assert store.search('alice','old-session',['legacy'])[0]['id'] == 17
        # Also verify non-FTS fallback with renamed columns.
        store.fts = False
        assert store.search('alice','old-session',['legacy'])[0]['id'] == 17
        with store.connect() as db:
            assert db.execute('PRAGMA foreign_key_check').fetchall() == []
            assert {'deleted_at','purge_after'} <= {row['name'] for row in db.execute('PRAGMA table_info(conversations)')}
            assert not db.execute("SELECT name FROM sqlite_master WHERE name IN ('sessions','exchanges','request_receipts','history_search')").fetchall()


def test_periodic_cleanup_task_runs_and_stops(settings):
    import asyncio
    from prompt_service.api.routes import clean_recycle_bin
    store = ConversationStore(settings.db_path)
    session_id = store.create_session('alice')
    store.delete_session('alice', session_id)
    with store.connect() as db:
        db.execute('UPDATE conversations SET purge_after=?', ('2000-01-01T00:00:00+00:00',))
    async def exercise():
        stop = asyncio.Event()
        task = asyncio.create_task(clean_recycle_bin(store, stop, interval_seconds=0.01))
        try:
            for _ in range(100):
                with store.connect() as db:
                    if db.execute('SELECT COUNT(*) FROM conversations').fetchone()[0] == 0:
                        break
                await asyncio.sleep(0.01)
            else:
                raise AssertionError('Scheduled cleanup did not remove expired session')
        finally:
            stop.set()
            await task
    asyncio.run(exercise())
