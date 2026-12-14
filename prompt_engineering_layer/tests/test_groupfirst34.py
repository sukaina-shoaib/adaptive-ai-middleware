import unittest
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend

class GroupFirstTests(unittest.TestCase):
    def run_case(self,*plans):
        b=SequenceBackend(*plans)
        e=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,atomic_handoff=True,group_first=True,bounded_repair=True))
        return e.engineer(EngineerRequest(prompt='Write code and its flowchart')),b
    def plan(self):
        return dict(action='ready',engineered_prompts=[dict(job_id='T1',output_type='code',prompt='Code'),dict(job_id='T2',output_type='diagram',prompt='Flowchart',depends_on=['T1'])],unified_groups=[dict(job_ids=['T1','T2'],prompt='Implement the algorithm and draw a flowchart matching that implementation.')])
    def test_unified(self):
        p=self.plan();r,b=self.run_case(p)
        self.assertEqual(r.routing_groups[0]['prompt'],p['unified_groups'][0]['prompt']);self.assertEqual(b.calls,1)
    def test_recovery(self):
        p=self.plan();bad=self.plan();bad['unified_groups']=[]
        r,b=self.run_case(bad,p);self.assertEqual(r.action,'ready');self.assertEqual(b.calls,2)
    def test_invalid_source(self):
        p=self.plan();bad=self.plan();bad['engineered_prompts'][0]['context_used']='invented'
        r,b=self.run_case(bad,p);self.assertEqual(r.action,'ready');self.assertEqual(b.calls,2)
    def test_fail_closed(self):
        p=self.plan();p['unified_groups']=[]
        r,b=self.run_case(p,p);self.assertEqual(r.action,'error');self.assertFalse(r.compression_input)
    def test_clarify(self):
        r,b=self.run_case(dict(action='clarify',question='Please attach the PDF.',unified_groups=[]));self.assertEqual(r.action,'clarify');self.assertFalse(r.compression_input)
