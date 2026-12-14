import unittest
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
from presentation.api import create_app
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from data.sqlite_storage import SQLiteStorage
from persistence.repositories import SessionRepository, ExactResultRepository
from tests.test_service import FakeBackend

class QualityTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.storage = SQLiteStorage(self.folder.name + '/test.db')
        self.repo = SessionRepository(self.storage)
        self.backend = FakeBackend({'action':'ready','engineered_prompts':[{'job_id':'T1','output_type':'text','prompt':'Explain caching.'}]})
        self.engine = PromptEngineeringEngine(self.backend, ReleaseConfig(), self.repo)
        self.client = TestClient(create_app(self.engine, 'test-secret'), raise_server_exceptions=False)
        self.headers = {'X-API-Key':'test-secret'}
    def post(self, payload):
        return self.client.post('/v1/engineer', headers=self.headers, json=payload)
    def test_smoke(self):
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.post({'prompt':'Explain caching'}).json()['action'], 'ready')
    def test_authentication(self):
        for method,path in [('POST','/v1/engineer'),('POST','/v1/sessions'),('POST','/v1/sessions/x/records'),('POST','/v1/sessions/x/engineer'),('DELETE','/v1/sessions/x')]:
            for headers in ({},{'X-API-Key':'wrong'}):
                self.assertEqual(self.client.request(method,path,headers=headers,json={'prompt':'test'}).status_code,401)
    def test_boundaries(self):
        for prompt in ('','   ','x'*24001,None,123):
            self.assertEqual(self.post({'prompt':prompt}).status_code,422)
        self.assertEqual(self.post({'prompt':'x'*24000}).status_code,200)
    def test_malformed_json(self):
        self.assertEqual(self.client.post('/v1/engineer',headers=self.headers,content='{').status_code,422)
    def test_sql_injection(self):
        sid=self.repo.create_session(); payload="'; DROP TABLE sessions; --"
        self.repo.add_record(sid,{'text':payload})
        self.assertEqual(self.repo.get_records(sid),[{'text':payload}])
        with self.assertRaises(KeyError): self.repo.get_records(payload)
    def test_session_isolation_and_delete(self):
        a,b=self.repo.create_session(),self.repo.create_session()
        self.repo.add_record(a,{'text':'private A'})
        self.assertEqual(self.repo.get_records(b),[])
        self.repo.delete_session(a)
        with self.storage.connection() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM records WHERE session_id=?',(a,)).fetchone()[0],0)
    def test_cache_roundtrip(self):
        cache=ExactResultRepository(self.storage)
        self.assertIsNone(cache.get_exact('missing'))
        cache.store_exact('key',{'value':1}); cache.store_exact('key',{'value':2})
        self.assertEqual(cache.get_exact('key'),{'value':2})
    def test_unknown_session(self):
        for suffix in ('records','engineer'):
            self.assertEqual(self.client.post('/v1/sessions/unknown/'+suffix,headers=self.headers,json={'prompt':'test'}).status_code,404)
    def test_recovery(self):
        original=self.backend.generate
        def fail(messages): raise RuntimeError('simulated failure')
        self.backend.generate=fail
        result=self.post({'prompt':'test'}).json()
        self.assertEqual(result['action'],'error'); self.assertFalse(result['compression_input'])
        self.backend.generate=original
        self.assertEqual(self.post({'prompt':'test'}).json()['action'],'ready')
    def test_concurrent_requests(self):
        def run(i):
            prompt=f'Explain caching {i}'
            with TestClient(self.client.app) as client:
                response=client.post('/v1/engineer',headers=self.headers,json={'prompt':prompt})
            return response.status_code,response.json()['compression_input']['original_request']['prompt']
        with ThreadPoolExecutor(max_workers=8) as pool:
            results=list(pool.map(run,range(40)))
        self.assertEqual(results,[(200,f'Explain caching {i}') for i in range(40)])
    def test_empty_service_key_rejected(self):
        for key in ('','   '):
            with self.assertRaises(ValueError): create_app(self.engine,key)
    def test_non_ascii_invalid_key(self):
        self.assertEqual(self.client.post('/v1/engineer',headers={'X-API-Key':b'\xff'},json={'prompt':'test'}).status_code,401)
