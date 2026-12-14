import unittest,json
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
from tests.test_semantic22 import plan
class SinglePassTests(unittest.TestCase):
    def test_one_call_and_styles(self):
        b=SequenceBackend(plan('Explain with examples.'))
        r=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,semantic_audit=True,adaptive=True)).engineer(EngineerRequest(prompt='Explain ML',styles=['examples','quick']))
        self.assertEqual(b.calls,1)
        self.assertEqual(r.metrics['attempts'],1)
        self.assertEqual(len(r.routing_groups[0]['style_requirements']),2)
        self.assertEqual(r.routing_groups[0]['original_instruction'],'Explain ML')
    def test_invalid_no_retry(self):
        b=SequenceBackend(ValueError('invalid'))
        r=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,repair=True,selective=True)).engineer(EngineerRequest(prompt='Explain'))
        self.assertEqual(b.calls,1); self.assertEqual(r.action,'error'); self.assertFalse(r.compression_input)
    def test_clarify_one_call(self):
        b=SequenceBackend({'action':'clarify','question':'Supply the PDF.'})
        r=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True)).engineer(EngineerRequest(prompt='Summarize PDF'))
        self.assertEqual(b.calls,1); self.assertEqual(r.action,'clarify')
