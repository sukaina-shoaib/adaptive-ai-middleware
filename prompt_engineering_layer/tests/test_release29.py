import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
class Release29Tests(unittest.TestCase):
    def test_canonical_single_call(self):
        raw={'action':'ready','relationships':['T1 depends on T2'],'constraints':['Be direct and avoid unnecessary elaboration.','No recursion'],'engineered_prompts':[{'job_id':'T1','output_type':'code','prompt':'Write sorting code without recursion.'},{'job_id':'T2','output_type':'diagram','prompt':'Draw its flowchart.','depends_on':['T1']}]}
        e=PromptEngineeringEngine(SequenceBackend(raw),ReleaseConfig(single_pass=True,canonical_metadata=True,bounded_repair=False))
        r=e.engineer(EngineerRequest(prompt='Write sorting code without recursion and its flowchart',styles=['quick']))
        self.assertEqual(r.metrics['attempts'],1)
        self.assertEqual(r.relationships,['T2 depends on T1'])
        self.assertEqual(r.constraints,['No recursion'])
        self.assertEqual(len(r.routing_groups),1)
    def test_invalid_no_retry(self):
        e=PromptEngineeringEngine(SequenceBackend({'action':'ready','engineered_prompts':[]}),ReleaseConfig(single_pass=True,canonical_metadata=True,bounded_repair=False))
        r=e.engineer(EngineerRequest(prompt='Explain ML'))
        self.assertEqual(r.action,'error'); self.assertEqual(r.metrics['attempts'],1); self.assertFalse(r.compression_input)
