import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend, plan
class Release20Tests(unittest.TestCase):
    def engine(self,*items):
        b=SequenceBackend(*items)
        return b,PromptEngineeringEngine(b,ReleaseConfig(adaptive=True,selective=True))
    def test_normalize(self):
        p=plan(); p['engineered_prompts'][0]['context_used']={}
        b,e=self.engine(p); self.assertEqual(e.engineer(EngineerRequest(prompt='Write code')).action,'ready'); self.assertEqual(b.calls,1)
    def test_invented_context(self):
        p=plan(); p['engineered_prompts'][0]['context_used']='source_content'
        b,e=self.engine(p); self.assertEqual(e.engineer(EngineerRequest(prompt='Write code')).engineered_prompts[0].context_used,'')
    def test_fallback(self):
        b,e=self.engine(ValueError('invalid'),ValueError('invalid'))
        r=e.engineer(EngineerRequest(prompt='Write code without recursion',selected_output_types=['code'],styles=['formal']))
        self.assertEqual(r.action,'ready'); self.assertEqual(r.metrics['optimization_mode'],'fallback'); self.assertIn('without recursion',r.engineered_prompts[0].prompt); self.assertEqual(b.calls,2)
    def test_multi_output_failure(self):
        b,e=self.engine(ValueError('invalid'),ValueError('invalid'))
        self.assertEqual(e.engineer(EngineerRequest(prompt='Write code and diagram',selected_output_types=['code','diagram'])).action,'error')
    def test_quantity_review(self):
        b,e=self.engine(plan(),plan()); e.engineer(EngineerRequest(prompt='Write 3 examples')); self.assertEqual(b.calls,2)
    def test_review_failure(self):
        b,e=self.engine({'action':'clarify','question':'Which source?'},ValueError('invalid'))
        self.assertEqual(e.engineer(EngineerRequest(prompt='Rewrite it')).action,'clarify'); self.assertEqual(b.calls,2)
