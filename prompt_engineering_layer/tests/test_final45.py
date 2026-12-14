import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
class Final45Tests(unittest.TestCase):
    def test_same_type_recovery(self):
        a=dict(id='T1',type='text',deps=[]); b=dict(id='T2',type='text',deps=[])
        bad=dict(decision='optimize',groups=[dict(prompt='Explain both',tasks=[a,b])])
        one=dict(decision='optimize',groups=[dict(prompt='Explain derivatives.',tasks=[a])])
        two=dict(decision='optimize',groups=[dict(prompt='Explain integration.',tasks=[b])])
        backend=SequenceBackend(bad,bad,one,two)
        e=PromptEngineeringEngine(backend,ReleaseConfig(single_pass=True,compact_plan=True,group_first=True,atomic_handoff=True,final_review=True))
        r=e.engineer(EngineerRequest(prompt='Explain derivatives and also explain integration.'))
        self.assertEqual(r.action,'ready'); self.assertEqual(len(r.routing_groups),2); self.assertEqual(r.metrics['attempts'],4)
        self.assertEqual([g['prompt'] for g in r.routing_groups],['Explain derivatives.','Explain integration.'])
    def test_review_recovers_omission(self):
        a=dict(id='T1',type='text'); b=dict(id='T2',type='text')
        first=dict(decision='optimize',groups=[dict(prompt='Explain derivatives.',tasks=[a])])
        reviewed=dict(decision='split',groups=[dict(prompt='Explain derivatives.',tasks=[a]),dict(prompt='Explain integration.',tasks=[b])])
        e=PromptEngineeringEngine(SequenceBackend(first,reviewed),ReleaseConfig(single_pass=True,compact_plan=True,group_first=True,atomic_handoff=True,final_review=True))
        r=e.engineer(EngineerRequest(prompt='Explain derivatives and integration separately.'))
        self.assertEqual(len(r.routing_groups),2)
