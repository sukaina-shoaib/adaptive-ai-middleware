import json, unittest
from unittest.mock import patch
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from model_infrastructure.configuration import CheckpointVerifier
from tests.test_final import SequenceBackend

class RecordingBackend(SequenceBackend):
    def generate(self,messages):
        self.messages=messages
        return super().generate(messages)

class GraphRepairTests(unittest.TestCase):
    def test_graph_targets_and_repair(self):
        tasks=[dict(id='T1',type='image'),dict(id='T2',type='code')]
        bad=dict(decision='optimize',groups=[dict(prompt='Both tasks',tasks=tasks)])
        good=dict(decision='split',groups=[dict(prompt='Draw a forest.',tasks=tasks[:1]),dict(prompt='Write a calculator.',tasks=tasks[1:])])
        b=RecordingBackend(bad,good)
        e=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,compact_plan=True,group_first=True,atomic_handoff=True,bounded_repair=True))
        with patch.dict('os.environ',{'PE_DEBUG_PLANS':'1'}):
            r=e.engineer(EngineerRequest(prompt='Draw a forest and write a calculator.'))
        self.assertEqual(r.action,'ready'); self.assertEqual(b.calls,2)
        self.assertEqual(len(r.routing_groups),2)
        targets=json.loads(b.messages[1]['content'])['graph_group_targets']
        self.assertEqual([x['job_ids'] for x in targets],[['T1'],['T2']])
        self.assertEqual(r.metrics['rejected_plans'][0]['plan'],bad)
    def test_current_adapter(self):
        CheckpointVerifier().verify(ReleaseConfig(adapter='models/final43_candidate'))
