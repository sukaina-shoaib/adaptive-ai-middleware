import json
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import pytest
from fastapi.testclient import TestClient
from prompt_service.api.security import digest
from prompt_service.config import Settings
from app import create_app
from prompt_service.infrastructure.model_backend import MockModelBackend as Backend

@pytest.fixture
def settings(tmp_path):
    s = replace(Settings(), db_path=tmp_path/'test.db', key_path=tmp_path/'keys.json')
    s.key_path.write_text(json.dumps({'alice':digest('alice-test-only'), 'bob':digest('bob-test-only')}))
    return s

A={'X-API-Key':'alice-test-only'}
B={'X-API-Key':'bob-test-only'}

def new_session(c, headers=A):
    r=c.post('/sessions', headers=headers)
    assert r.status_code==201
    return r.json()['session_id']

def optimize(c, sid, prompt='Explain queues.', headers=A, **kwargs):
    return c.post('/optimize', headers=headers, json={'session_id':sid,'prompt':prompt,**kwargs})

def record(c,sid,eid,answer,headers=A):
    return c.post('/messages',headers=headers,json={'session_id':sid,'exchange_id':eid,'answer':answer})

def test_api_flow_and_persistence(settings):
    with TestClient(create_app(settings)) as c:
        assert c.get('/health').json()['mode']=='mock'
        sid=new_session(c)
        r=optimize(c,sid,output_types=['text'],detected_output_types=['code'])
        assert r.status_code==200, r.text
        out=r.json(); assert out['action']=='continue' and out['mode']=='mock'
        assert out['payload']['schema_version']=='1.0'
        assert out['payload']['original']['output_types']==['text']
        assert 'result' not in out
        assert optimize(c,sid).status_code==409
        assert record(c,sid,out['exchange_id'],'FIFO ACTUAL_ANSWER').status_code==200
        assert record(c,sid,out['exchange_id'],'Duplicate').status_code==422
    with TestClient(create_app(settings)) as c:
        out=optimize(c,sid,'Explain it.').json()
        assert 'ACTUAL_ANSWER' in ' '.join(out['payload']['original']['context'])
        assert c.get('/history/'+sid,headers=A).json()['exchanges'][0]['state']=='awaiting_answer'
        assert c.post('/sessions/'+sid+'/cancel',headers=A).status_code==200
        assert optimize(c,sid,'New subject',new_topic=True).json()['payload']['original']['context']==[]

def test_api_isolation_and_delete(settings):
    with TestClient(create_app(settings)) as c:
        assert c.post('/sessions').status_code==401
        assert c.post('/sessions',headers={'X-API-Key':'wrong'}).status_code==401
        sid=new_session(c); bob=new_session(c,B)
        out=optimize(c,sid,'ALICE_PRIVATE').json()
        assert record(c,sid,out['exchange_id'],'secret',B).status_code==404
        assert optimize(c,sid,headers=B).status_code==404
        assert c.get('/history/'+sid,headers=B).status_code==404
        assert c.post('/sessions/'+sid+'/cancel',headers=B).status_code==404
        assert c.delete('/sessions/'+sid,headers=B).status_code==404
        assert c.post('/clarify',headers=B,json={'session_id':sid,'reply':'wrong'}).status_code==404
        assert optimize(c,bob,headers=B).json()['payload']['original']['context']==[]
        assert c.delete('/sessions/'+sid,headers=A).status_code==200
        assert c.get('/history/'+sid,headers=A).status_code==404

def test_api_validation(settings):
    with TestClient(create_app(settings)) as c:
        sid=new_session(c)
        assert optimize(c,sid,'   ').status_code==422
        assert optimize(c,sid,output_types=['bad']).status_code==422
        assert optimize(c,sid,output_types=['code','code']).status_code==422
        assert optimize(c,sid,user_id='bob').status_code==422
        assert optimize(c,sid,history_ids=[True]).status_code==422
        assert c.post('/clarify',headers=A,json={'session_id':sid,'reply':'nothing'}).status_code==422
        r=optimize(c,sid,source_content=['abcdef '*6500]); assert r.status_code==200 and r.json()['action']=='resubmit' and r.json()['payload'] is None

class ClarifyingBackend(Backend):
    def run_batch(self,jobs):
        results=super().run_batch(jobs)
        for job,result in zip(jobs,results):
            if job['request']['prompt']=='Create my sales chart.':
                result['prediction']=json.dumps({'status':'needs_clarification','tasks':[],'clarification':'What are the sales values?'})
        return results

def test_api_clarification_restart(settings):
    with TestClient(create_app(settings,ClarifyingBackend)) as c:
        sid=new_session(c)
        out=optimize(c,sid,'Create my sales chart.',output_types=['chart'],styles=['structured']).json()
        assert out['action']=='ask_user' and out['payload'] is None
    with TestClient(create_app(settings,ClarifyingBackend)) as c:
        r=c.post('/clarify',headers=A,json={'session_id':sid,'reply':'January 100.'})
        assert r.status_code==200,r.text
        reply=r.json(); assert reply['action']=='continue' and reply['exchange_id']==out['exchange_id']
        assert reply['payload']['original']['output_types']==['chart']
        assert reply['payload']['original']['styles']==['structured']
        assert 'What are the sales values?' in ' '.join(reply['payload']['original']['context'])
        assert record(c,sid,reply['exchange_id'],'January: 100').status_code==200

def test_api_concurrent_sessions(settings):
    with TestClient(create_app(settings)) as c:
        def run(i):
            sid=new_session(c)
            out=optimize(c,sid,f'Private marker {i}').json()
            assert record(c,sid,out['exchange_id'],f'Answer marker {i}').status_code==200
            follow=optimize(c,sid,'Explain it.').json()
            context=' '.join(follow['payload']['original']['context'])
            assert f'Answer marker {i}' in context
            assert all(f'Answer marker {j}' not in context for j in range(4) if j!=i)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run,range(4)))


# Additional service hardening checks. No real model is needed.
def test_body_limit_and_private_response_headers(settings):
    small = replace(settings, max_body_bytes=256)
    with TestClient(create_app(small)) as c:
        sid = new_session(c)
        r = optimize(c, sid, 'x' * 500)
        assert r.status_code == 413
        assert r.headers['cache-control'] == 'no-store'
        assert len(r.headers['x-request-id']) == 32
        # A streaming body without a declared length must be limited as well.
        r = c.post('/optimize', headers={**A, 'Content-Type': 'application/json'},
                   content=iter([b'x' * 200, b'y' * 200]))
        assert r.status_code == 413
        assert c.get('/history/'+sid, headers=A).json()['exchanges'] == []
        assert c.get('/health').headers['cache-control'] == 'no-store'
        assert c.get('/history/'+sid, headers=B).status_code == 404
        assert optimize(c, sid, 'Short prompt').status_code == 200


def test_request_replay_persists_and_answer_retry_is_safe(settings):
    calls = []
    class CountingBackend(Backend):
        def run_batch(self, jobs):
            calls.extend(jobs)
            return super().run_batch(jobs)
    with TestClient(create_app(settings, CountingBackend)) as c:
        sid = new_session(c)
        first = optimize(c, sid, 'Explain queues.', request_id='turn-1').json()
        assert first['action'] == 'continue' and not first['replayed']
        again = optimize(c, sid, 'Explain queues.', request_id='turn-1').json()
        assert again['replayed'] and again['payload'] == first['payload']
        assert again['exchange_id'] == first['exchange_id']
        assert len(calls) == 1
        assert optimize(c, sid, 'Changed prompt', request_id='turn-1').status_code == 409
        assert optimize(c, sid, headers=B, request_id='turn-1').status_code == 404
        assert record(c, sid, first['exchange_id'], 'Final answer.').status_code == 200
        assert record(c, sid, first['exchange_id'], 'Final answer.').status_code == 200
        assert record(c, sid, first['exchange_id'], 'Changed answer.').status_code == 422
    with TestClient(create_app(settings, CountingBackend)) as c:
        replay = optimize(c, sid, 'Explain queues.', request_id='turn-1').json()
        assert replay['replayed'] and replay['exchange_id'] == first['exchange_id']
        assert len(calls) == 1
        assert len(c.get('/history/'+sid, headers=A).json()['exchanges']) == 1
        assert c.delete('/sessions/'+sid+'/permanent', headers=A).status_code == 200
        assert optimize(c, sid, request_id='turn-1').status_code == 404
    import sqlite3
    with sqlite3.connect(settings.db_path) as db:
        assert db.execute('SELECT COUNT(*) FROM request_replay_cache').fetchone()[0] == 0


def test_clarification_replay_and_cancelled_request(settings):
    with TestClient(create_app(settings, ClarifyingBackend)) as c:
        sid = new_session(c)
        first = optimize(c, sid, 'Create my sales chart.', output_types=['chart'],
                         request_id='question').json()
        assert first['action'] == 'ask_user'
        replay = optimize(c, sid, 'Create my sales chart.', output_types=['chart'],
                          request_id='question').json()
        assert replay['replayed'] and replay['message'] == first['message']
        body = {'session_id': sid, 'reply': 'January 100.', 'request_id': 'reply'}
        reply = c.post('/clarify', headers=A, json=body).json()
        assert reply['action'] == 'continue'
        assert c.post('/clarify', headers=A, json=body).json()['replayed']
        assert c.post('/sessions/'+sid+'/cancel', headers=A).status_code == 200
        assert c.post('/clarify', headers=A, json=body).status_code == 409
        assert optimize(c, sid, request_id='new').status_code == 200


def test_storage_failure_does_not_leak_private_details(settings, monkeypatch):
    import sqlite3
    with TestClient(create_app(settings)) as c:
        sid = new_session(c)
        store = c.app.state.engine.store
        def busy(*args):
            raise sqlite3.OperationalError('database is locked')
        with monkeypatch.context() as m:
            m.setattr(store, 'active', busy)
            r = optimize(c, sid)
            assert r.status_code == 503 and r.headers['Retry-After'] == '2'
        def broken(*args):
            raise sqlite3.OperationalError('PRIVATE_INTERNAL_SQL')
        with monkeypatch.context() as m:
            m.setattr(store, 'active', broken)
            r = optimize(c, sid)
            assert r.status_code == 500
            assert 'PRIVATE_INTERNAL_SQL' not in r.text
        assert c.get('/health').json()['admission']['active'] == 0
        assert optimize(c, sid).status_code == 200


def test_receipt_retention_and_expiry(settings):
    from prompt_service.infrastructure import database
    import sqlite3
    with TestClient(create_app(settings)) as c:
        sid = new_session(c)
        first = optimize(c, sid, request_id='old').json()
        assert record(c, sid, first['exchange_id'], 'Answer').status_code == 200
        with sqlite3.connect(settings.db_path) as db:
            db.execute('UPDATE request_replay_cache SET created_at=0 WHERE request_id=?', ('old',))
        fresh = optimize(c, sid, request_id='old').json()
        assert not fresh['replayed'] and fresh['exchange_id'] != first['exchange_id']
        assert record(c, sid, fresh['exchange_id'], 'Answer').status_code == 200
        # Temporarily use a small receipt cap; conversation history is not pruned.
        from unittest.mock import patch
        with patch.object(database, 'RECEIPT_LIMIT', 2):
            for i in range(3):
                out = optimize(c, sid, request_id=f'cap-{i}').json()
                assert record(c, sid, out['exchange_id'], 'Answer').status_code == 200
        with sqlite3.connect(settings.db_path) as db:
            assert db.execute('SELECT COUNT(*) FROM request_replay_cache').fetchone()[0] == 2
            assert db.execute('SELECT COUNT(*) FROM conversation_exchanges').fetchone()[0] == 5


def test_inference_failure_and_recovery(settings):
    class FailOnceBackend(Backend):
        failed = False
        def run_batch(self, jobs):
            if not self.failed:
                self.failed = True
                raise RuntimeError('PRIVATE_MODEL_DETAIL')
            return super().run_batch(jobs)
    with TestClient(create_app(settings, FailOnceBackend)) as c:
        sid = new_session(c)
        r = optimize(c, sid, request_id='retry-me')
        assert r.status_code == 503 and 'PRIVATE_MODEL_DETAIL' not in r.text
        assert c.get('/health').json()['admission']['active'] == 0
        r = optimize(c, sid, request_id='retry-me')
        assert r.status_code == 200 and r.json()['action'] == 'continue'
