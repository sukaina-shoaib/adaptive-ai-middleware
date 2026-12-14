import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from model_infrastructure.configuration import CheckpointVerifier
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
from tests.test_semantic22 import plan
class Release28Tests(unittest.TestCase):
    def run_case(self, verdict):
        b=SequenceBackend(plan('You are doing breakfast.'), {'verdict':verdict})
        return PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,acceptance_gate=True)).engineer(EngineerRequest(prompt='i am doing breakfast'))
    def test_preserve(self):
        r=self.run_case('preserve'); self.assertEqual(r.action,'ready'); self.assertEqual(r.engineered_prompts[0].prompt,'i am doing breakfast'); self.assertEqual(r.metrics['attempts'],2)
    def test_reject(self):
        r=self.run_case('reject'); self.assertEqual(r.action,'error'); self.assertFalse(r.compression_input)
    def test_invalid(self):
        self.assertEqual(self.run_case('unknown').action,'error')
    def test_accept(self):
        self.assertEqual(self.run_case('accept').metrics['optimization_mode'],'semantic_reviewed')
