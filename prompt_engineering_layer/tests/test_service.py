import unittest,json,tempfile
from business.domain import EngineerRequest,PlanBuilder
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from data.sqlite_storage import SQLiteStorage
from persistence.repositories import SessionRepository

class FakeBackend:
    def __init__(self, output): self.output=output
    def generate(self,messages): return self.output

class Tests(unittest.TestCase):
    def test_examples(self):
        for line in __import__('pathlib').Path('tests/legacy_examples.jsonl').read_text().splitlines():
            row=json.loads(line); req=EngineerRequest(**row['input'])
            result=PromptEngineeringEngine(FakeBackend(row['output']),ReleaseConfig()).engineer(req)
            self.assertEqual(result.action,row['output']['action'])
            self.assertEqual(bool(result.compression_input),result.action=='ready')
    def test_cycle(self):
        raw={'action':'ready','engineered_prompts':[{'job_id':'T1','output_type':'text','prompt':'test','depends_on':['T1']}]}
        with self.assertRaises(ValueError): PlanBuilder().build_plan(raw,EngineerRequest(prompt='test'))
    def test_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=SessionRepository(SQLiteStorage(folder+'/test.db')); sid=repo.create_session(); repo.add_record(sid,{'text':'hello'}); self.assertEqual(repo.get_records(sid),[{'text':'hello'}]); repo.delete_session(sid)
            with self.assertRaises(KeyError): repo.get_records(sid)
if __name__=='__main__': unittest.main()
