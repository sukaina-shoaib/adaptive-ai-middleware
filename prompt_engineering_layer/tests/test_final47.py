import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
class Final47Tests(unittest.TestCase):
    def test_complete_repair_accepted(self):
        a=dict(id='T1',type='image',deps=[]); b=dict(id='T2',type='code',deps=[])
        bad=dict(decision='optimize',groups=[dict(prompt='Both',tasks=[a,b])])
        good=dict(decision='split',question='Draw forest and write calculator.',groups=[dict(prompt='Draw forest.',tasks=[a]),dict(prompt='Write calculator.',tasks=[b])])
        e=PromptEngineeringEngine(SequenceBackend(bad,bad,good),ReleaseConfig(single_pass=True,compact_plan=True,group_first=True,atomic_handoff=True,bounded_repair=True))
        r=e.engineer(EngineerRequest(prompt='Draw forest and write calculator.'))
        self.assertEqual(r.action,'ready'); self.assertEqual(len(r.routing_groups),2); self.assertEqual(r.metrics['attempts'],3)
