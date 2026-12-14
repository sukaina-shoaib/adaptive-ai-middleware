import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
from tests.test_semantic22 import plan
class Release26Tests(unittest.TestCase):
    def test_bounded_repair(self):
        b=SequenceBackend(ValueError('invalid'),plan('Explain with examples.'))
        r=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,bounded_repair=True)).engineer(EngineerRequest(prompt='Explain ML',styles=['examples']))
        self.assertEqual(r.action,'ready'); self.assertEqual(r.metrics['attempts'],2); self.assertEqual(r.metrics['optimization_mode'],'structural_repair')
    def test_no_unbounded_retry(self):
        b=SequenceBackend(ValueError('invalid'),ValueError('invalid again'))
        r=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,bounded_repair=True)).engineer(EngineerRequest(prompt='Explain ML'))
        self.assertEqual(r.action,'error'); self.assertEqual(b.calls,2); self.assertFalse(r.compression_input)
