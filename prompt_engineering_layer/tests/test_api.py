import unittest,tempfile
from fastapi.testclient import TestClient
from presentation.api import create_app
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from data.sqlite_storage import SQLiteStorage
from persistence.repositories import SessionRepository
from tests.test_service import FakeBackend
class ApiTests(unittest.TestCase):
 def test_contract(self):
  with tempfile.TemporaryDirectory() as d:
   engine=PromptEngineeringEngine(FakeBackend({'action':'ready','engineered_prompts':[{'job_id':'T1','output_type':'text','prompt':'Explain caching.'}]}),ReleaseConfig(),SessionRepository(SQLiteStorage(d+'/db')))
   client=TestClient(create_app(engine,'test')); h={'X-API-Key':'test'}
   self.assertEqual(client.post('/v1/engineer',json={'prompt':'Explain caching'}).status_code,401)
   r=client.post('/v1/engineer',headers=h,json={'prompt':'Explain caching'});self.assertEqual(r.status_code,200);self.assertEqual(r.json()['compression_input']['original_request']['prompt'],'Explain caching')
   sid=client.post('/v1/sessions',headers=h).json()['session_id'];self.assertEqual(client.post(f'/v1/sessions/{sid}/records',headers=h,json={'text':'prior'}).status_code,200)
   r=client.post(f'/v1/sessions/{sid}/engineer',headers=h,json={'prompt':'Explain caching'});self.assertEqual(r.json()['compression_input']['original_request']['context']['session_records'],[{'text':'prior'}])
