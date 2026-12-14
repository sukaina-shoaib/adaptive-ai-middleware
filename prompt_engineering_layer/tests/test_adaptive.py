import unittest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from model_infrastructure.configuration import CheckpointVerifier
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend, plan
class AdaptiveTests(unittest.TestCase):
    def test_preserve(self):
        candidate=plan('informal'); review=plan(); review['techniques']=['preserve']
        req=EngineerRequest(prompt='Write code without recursion.',context={'notes':'data'})
        r=PromptEngineeringEngine(SequenceBackend(candidate,review),ReleaseConfig(adaptive=True)).engineer(req)
        self.assertEqual(r.engineered_prompts[0].prompt,req.prompt)
        self.assertEqual(r.engineered_prompts[0].style,'')
        self.assertEqual(r.compression_input['protected_metadata']['job_context']['T1'],req.context)
    def test_reconsider_clarification(self):
        r=PromptEngineeringEngine(SequenceBackend({'action':'clarify','question':'Who?'},plan()),ReleaseConfig(adaptive=True)).engineer(EngineerRequest(prompt='Explain to a beginner'))
        self.assertEqual(r.action,'ready')
    def test_invalid_review_fails_closed(self):
        r=PromptEngineeringEngine(SequenceBackend(plan(),plan(deps=['T1'])),ReleaseConfig(adaptive=True)).engineer(EngineerRequest(prompt='Write code'))
        self.assertEqual(r.action,'error')
    def test_active_adapter_checksum(self):
        CheckpointVerifier().verify(ReleaseConfig(adapter='models/final43_candidate'))
